"""接收自然语言问题，执行模型请求的工具，并回填结果。"""

import argparse
import json
import os
import sys

from calculator import TOOL_NAME, TOOL_SPEC, calculate


DEFAULT_BASE_URL = "http://127.0.0.1:11434/v1"
DEFAULT_MODEL = "qwen2.5-coder:14b"
MAX_TOOL_ROUNDS = 4

# 系统提示词约定模型负责理解题意、组织算式和解释结果，计算交给工具。
SYSTEM_PROMPT = (
    "你是计算助手。用户需要运算时必须调用 calculate，将问题转换为十进制算式。"
    "百分数用数字除以 100 表示。信息不足时请询问用户。"
    "收到成功的工具结果后，用用户的语言简洁回答，说明算式、结果和适用的单位。"
    "工具失败时可修正算式。遇到除零等无定义运算，请解释原因。"
    "工具没有给出数值时，不得编造结果。"
)
# 本地 Qwen 使用自己的工具模板。追加提示可让调用格式与该模板一致。
QWEN_CODER_TOOL_PROMPT = (
    '\n发起调用时，按模型工具模板直接输出 <tool_call>，其中放一个 JSON 对象，再以 </tool_call> 结束。'
    '例如 <tool_call>{"name":"calculate","arguments":{"expression":"2+2"}}</tool_call>。'
    '收到工具结果后正常回答。'
)


def execute_call(name: str, arguments: str) -> dict:
    # 复核模型选中的工具名。这里只有 calculate 可以执行。
    if name != TOOL_NAME:
        return {"ok": False, "error": f"可用工具为 {TOOL_NAME}，请使用正确的工具名。"}
    # Function Calling 的 arguments 是 JSON 字符串，解码后才能检查字段和值的类型。
    try:
        args = json.loads(arguments)
    except json.JSONDecodeError:
        return {"ok": False, "error": "参数必须是有效的 JSON 对象。"}
    if not isinstance(args, dict) or set(args) != {"expression"} or not isinstance(args["expression"], str):
        return {"ok": False, "error": "请提供唯一的字符串参数 expression。"}
    # 成功和失败都返回字典，模型可据此引用结果、修正算式或解释错误。
    try:
        result = calculate(args["expression"])
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}
    return {"ok": True, "expression": args["expression"], "result": result}


def qwen_text_call(content: str, round_index: int) -> dict | None:
    """识别本地 Qwen 放在正文开头的工具请求。"""
    # 兼容带 <tool_call> 标签的正文和直接以 JSON 对象开头的正文。
    content = content.removeprefix("<tool_call>").lstrip()
    if not content.startswith("{"):
        return None
    try:
        # 部分响应在调用对象后附带了预写答案。执行工具后再让模型作答。
        request, _ = json.JSONDecoder().raw_decode(content)
    except json.JSONDecodeError:
        return None
    if (
        not isinstance(request, dict)
        or set(request) != {"name", "arguments"}
        or request["name"] != TOOL_NAME
        or not isinstance(request["arguments"], dict)
    ):
        return None
    # 正文调用没有 API 分配的 ID。按轮次生成 ID，供后续 tool 消息配对。
    return {
        "id": f"call_qwen_text_{round_index + 1}",
        "type": "function",
        "function": {"name": TOOL_NAME, "arguments": json.dumps(request["arguments"], ensure_ascii=False)},
    }


def run_agent(client, model: str, question: str, trace=print) -> str:
    # client 用于请求模型，trace 默认打印轨迹。测试可传入替身观测这两个接口。
    is_qwen_coder = model.split(":", 1)[0] == "qwen2.5-coder"
    system_prompt = SYSTEM_PROMPT + QWEN_CODER_TOOL_PROMPT if is_qwen_coder else SYSTEM_PROMPT
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]
    for round_index in range(MAX_TOOL_ROUNDS):
        # 每轮发送工具说明及完整对话历史。auto 允许模型自行决定是否需要工具。
        response = client.chat.completions.create(
            model=model, messages=messages, tools=[TOOL_SPEC], tool_choice="auto", temperature=0
        )
        message = response.choices[0].message
        assistant_content = (message.content or "").strip()
        # 将 SDK 的调用对象整理成消息字典，保留调用 ID、工具名和原始参数。
        calls = [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.function.name, "arguments": call.function.arguments},
            }
            for call in message.tool_calls or []
        ]
        # 优先使用原生 tool_calls。只有指定 Qwen 模型没有返回原生调用时才解析正文。
        if not calls and is_qwen_coder:
            text_call = qwen_text_call(assistant_content, round_index)
            if text_call:
                trace("[调用格式] Qwen 正文 JSON")
                calls.append(text_call)
                assistant_content = ""
        # 模型无需继续计算时，用当前正文作为最终回答。
        if not calls:
            return assistant_content

        # 同一轮先回填 assistant 消息，再按调用 ID 追加每个工具结果。
        messages.append({"role": "assistant", "content": assistant_content, "tool_calls": calls})
        for call in calls:
            name = call["function"]["name"]
            arguments = call["function"]["arguments"]
            observation = execute_call(name, arguments)
            # tool 消息的 content 接收字符串，因此要把观察结果字典转成 JSON。
            content = json.dumps(observation, ensure_ascii=False)
            trace(f"[工具调用] {call['id']} {name} {arguments}")
            trace(f"[工具结果] {content}")
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": content})

    # 达到上限后继续请求一次，让模型总结已有信息。这次请求省略工具清单。
    messages.append({
        "role": "user",
        "content": "工具轮次已达上限。请根据已有工具结果回答原问题，并明确说明无法计算的部分。",
    })
    response = client.chat.completions.create(model=model, messages=messages, temperature=0)
    return (response.choices[0].message.content or "").strip()


def main() -> int:
    # 命令行参数优先，其次读取环境变量，最后使用本机 Ollama 默认地址和模型。
    parser = argparse.ArgumentParser(description="使用大模型和 Function Calling 的计算器")
    parser.add_argument("question", nargs="?", help="用自然语言提出计算问题")
    parser.add_argument("--base-url", default=os.getenv("LLM_BASE_URL", DEFAULT_BASE_URL))
    parser.add_argument("--model", default=os.getenv("LLM_MODEL", DEFAULT_MODEL))
    args = parser.parse_args()
    question = (args.question or "").strip()
    if not question:
        parser.error("请输入需要计算的问题。")

    # 在命令行入口导入 SDK，离线测试可以直接导入上面的函数。
    from openai import APIConnectionError, APIError, APIStatusError, OpenAI

    # 默认 Ollama 地址使用 SDK 所需的占位字符串，其他地址从环境读取凭据。
    if args.base_url.rstrip("/") == DEFAULT_BASE_URL:
        api_key = "ollama"
    else:
        api_key = os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            parser.error("请在当前终端设置 LLM_API_KEY。")

    # with 会在请求结束后关闭客户端。不同 API 错误对应不同的终端提示。
    try:
        with OpenAI(base_url=args.base_url, api_key=api_key, timeout=120.0, max_retries=0) as client:
            answer = run_agent(client, args.model, question)
    except APIConnectionError:
        print("连接模型服务失败或超时，请检查服务和 API 地址。", file=sys.stderr)
        return 1
    except APIStatusError as exc:
        print(f"模型服务返回 HTTP {exc.status_code}，请检查模型名、工具调用能力和鉴权配置。", file=sys.stderr)
        return 1
    except APIError as exc:
        print(f"模型请求失败（{type(exc).__name__}）。", file=sys.stderr)
        return 1

    if not answer:
        print("模型没有返回最终回答。", file=sys.stderr)
        return 1
    print(f"[最终回答] {answer}")
    return 0


# 直接运行此文件时进入命令行入口，退出状态交给调用终端。
if __name__ == "__main__":
    raise SystemExit(main())
