"""兼容 OpenAI Chat Completions 的计算器工具调用入口。"""

import argparse
import json
import math
import os
import sys
from urllib import error, parse, request

from calculator import CALCULATOR_TOOL, calculate

SYSTEM_PROMPT = (
    "你是中文计算器助手。涉及算术运算时，必须调用 calculate 工具，不要自行猜测结果。"
    "工具参数使用英文算术表达式。可以在同一轮调用多个工具，也可以根据前一轮结果继续调用。"
    "以工具实际返回的结果为依据，用简洁中文回答；工具报错时可修正表达式重试，"
    "无法计算则说明原因。非计算问题请说明本助手用于算术计算。"
)


class OpenAICompatibleClient:
    def __init__(self, api_key, base_url, model, timeout=30):
        if not isinstance(api_key, str) or not api_key.strip():
            raise ValueError("请先设置 OPENAI_API_KEY；无需密钥的演示可运行 python main.py --demo")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("请设置 OPENAI_MODEL，选择支持 Chat Completions 工具调用的模型")
        address = parse.urlsplit(base_url)
        if address.scheme not in {"http", "https"} or not address.netloc or address.query or address.fragment:
            raise ValueError("OPENAI_BASE_URL 应为服务的 API 根地址，例如 https://api.openai.com/v1")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout 必须为正的有限数值")
        self.api_key, self.model = api_key.strip(), model.strip()
        self.url, self.timeout = base_url.rstrip("/") + "/chat/completions", timeout

    def complete(self, messages):
        payload = {"model": self.model, "messages": messages,
                   "tools": [CALCULATOR_TOOL], "tool_choice": "auto", "stream": False}
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        req = request.Request(self.url, data=body, method="POST", headers={
            "Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"})
        try:
            with request.urlopen(req, timeout=self.timeout) as response:
                data = json.load(response)
        except error.HTTPError as exc:
            # 不输出密钥、请求头或服务端原始响应。
            raise RuntimeError(f"大模型请求失败（HTTP {exc.code}），请检查服务地址、模型名和密钥") from exc
        except (error.URLError, TimeoutError, OSError) as exc:
            raise RuntimeError("无法连接大模型服务或请求超时，请检查网络和 API 地址") from exc
        except (json.JSONDecodeError, UnicodeError) as exc:
            raise RuntimeError("大模型服务返回了无效的 JSON") from exc
        try:
            choice = data["choices"][0]
            if choice.get("finish_reason") == "length":
                raise RuntimeError("模型回复被长度限制截断，请缩短问题后重试")
            message = choice["message"]
            if not isinstance(message, dict) or message.get("role") != "assistant":
                raise ValueError("invalid assistant message")
            return message
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise RuntimeError("服务返回格式不符合 Chat Completions 协议") from exc


def execute_tool(name, arguments):
    """工具白名单及参数检查；错误也作为工具结果交回模型。"""
    try:
        if name != "calculate":
            raise ValueError(f"未知工具：{name}")
        if not isinstance(arguments, str) or len(arguments) > 4096:
            raise ValueError("工具参数必须是长度不超过 4096 的 JSON 字符串")
        params = json.loads(arguments)
        if not isinstance(params, dict) or set(params) != {"expression"}:
            raise ValueError("工具参数必须且只能包含 expression 字段")
        result = calculate(params["expression"])
        return {"ok": True, "expression": params["expression"], "result": result}
    except (ValueError, RecursionError) as exc:
        return {"ok": False, "error": str(exc)}


def run_turn(client, question, history=None, max_tool_rounds=4, trace=None):
    if not isinstance(question, str) or not question.strip():
        raise ValueError("问题不能为空")
    if not isinstance(max_tool_rounds, int) or not 1 <= max_tool_rounds <= 10:
        raise ValueError("工具调用轮数应为 1 到 10 的整数")
    # 只在成功返回后交给调用方保存，失败不会破坏之前的对话历史。
    messages = list(history) if history is not None else [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.append({"role": "user", "content": question.strip()})
    for round_index in range(max_tool_rounds + 1):
        message = client.complete(messages)
        calls = message.get("tool_calls")
        if calls is None:
            calls = []
        if not isinstance(calls, list) or len(calls) > 8:
            raise RuntimeError("每轮工具调用必须是列表，且最多允许 8 次")
        if not calls:
            answer = message.get("content") or message.get("refusal")
            if not isinstance(answer, str) or not answer.strip():
                raise RuntimeError("模型没有返回回答或工具调用")
            messages.append({"role": "assistant", "content": answer})
            return answer, messages
        if round_index == max_tool_rounds:
            raise RuntimeError("达到工具调用轮数上限，已停止；请把问题拆成更简单的步骤")

        # 完整保存 assistant.tool_calls，再逐个追加具有相同 ID 的工具结果。
        call_ids = set()
        for call in calls:
            if not isinstance(call, dict) or call.get("type") != "function":
                raise RuntimeError("只支持 function 类型的工具调用")
            call_id = call.get("id")
            if not isinstance(call_id, str) or not call_id or call_id in call_ids:
                raise RuntimeError("工具调用 ID 缺失或重复")
            if not isinstance(call.get("function"), dict):
                raise RuntimeError("工具调用缺少 function 对象")
            call_ids.add(call_id)
        messages.append({"role": "assistant", "content": message.get("content"), "tool_calls": calls})
        for call in calls:
            function = call["function"]
            result = execute_tool(function.get("name"), function.get("arguments"))
            messages.append({"role": "tool", "tool_call_id": call["id"],
                             "content": json.dumps(result, ensure_ascii=False, allow_nan=False)})
            if trace is not None:
                trace(function.get("name"), function.get("arguments"), result)
    raise RuntimeError("工具调用未能完成")


def print_tool(name, arguments, result):
    print(f"[工具调用] {name} {arguments}")
    print("[工具结果] " + json.dumps(result, ensure_ascii=False))


def main(argv=None):
    parser = argparse.ArgumentParser(description="大模型计算器：自然语言 → 工具调用 → 计算结果 → 模型回答")
    parser.add_argument("question", nargs="?", help="计算问题；不填则进入连续对话")
    parser.add_argument("--demo", action="store_true", help="运行固定的离线协议演示，不连接真实大模型")
    parser.add_argument("--max-tool-rounds", type=int, default=4)
    args = parser.parse_args(argv)
    try:
        if args.demo:
            if args.question:
                parser.error("离线演示使用固定问题，请不要同时传入 question")
            from demo import DEMO_QUESTION, DemoClient
            print("[离线演示] 模型回复为预设示例；计算器真实执行，不请求大模型 API。")
            print("你：" + DEMO_QUESTION)
            answer, _ = run_turn(DemoClient(), DEMO_QUESTION, max_tool_rounds=args.max_tool_rounds,
                                 trace=print_tool)
            print("助手：" + answer)
            return 0
        client = OpenAICompatibleClient(
            api_key=os.getenv("OPENAI_API_KEY", ""),
            base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            model=os.getenv("OPENAI_MODEL", ""),
        )
        if args.question:
            answer, _ = run_turn(client, args.question, max_tool_rounds=args.max_tool_rounds, trace=print_tool)
            print("助手：" + answer)
            return 0
        print("计算器已就绪，输入 exit 或 quit 退出。")
        history = None
        while True:
            question = input("你：").strip()
            if question.lower() in {"exit", "quit"}:
                return 0
            if not question:
                continue
            try:
                answer, history = run_turn(client, question, history=history,
                                           max_tool_rounds=args.max_tool_rounds, trace=print_tool)
                print("助手：" + answer)
            except (ValueError, RuntimeError) as exc:
                print(f"错误：{exc}", file=sys.stderr)
    except (EOFError, KeyboardInterrupt):
        print("\n已退出。")
        return 0
    except (ValueError, RuntimeError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
