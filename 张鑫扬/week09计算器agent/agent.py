"""
Function Call 版 Agent 计算器主循环。

循环只负责「问模型 → 解析 tool_calls → 执行 → 回填观察 → 再问」；
工具的定义与执行全部在 tools.py，与循环解耦。
emit 回调让每完成一步就推一次事件给前端——「看着它一步步算」
和「最后蹦出一个 JSON」是完全不同的观感。
"""

import json
import time
from typing import Callable

import llm_client
import tools

SYSTEM_PROMPT = """你是计算器助手，所有加减乘除必须通过工具完成。

规则：
1. 任何算术都必须调用工具，绝不自己心算——这是本练习的核心约束。
2. 复合运算（如 (3+5)*12/4）拆成多次工具调用：先算括号里，再把结果作为下一步输入。
3. 全部算完后，用一句话向用户报告最终结果，不要再调用工具。
4. 除数为 0 或工具报错时，向用户如实说明原因，不要编造结果。"""

Emit = Callable[[dict], None]


def _noop(_event: dict) -> None:
    pass


def _print_json(title: str, payload) -> None:
    """调试输出：每轮 LLM 请求/返回、每次工具请求/返回都打印，轨迹全程可见。"""
    print(f"\n===== {title} =====")
    print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))


class CalculatorProvider:
    """工具接入方：schema 直接交给模型，tool_calls 直接落到进程内 Python 函数。"""

    name = "calculator"

    def openai_tools(self) -> list[dict]:
        return tools.get_specs()

    async def call(self, tool_name: str, args: dict) -> dict:
        return tools.dispatch(tool_name, args)


def _assistant_msg(msg) -> dict:
    """assistant 消息必须连同 tool_calls 整体回填一次，否则下一轮请求会 400。"""
    return {
        "role": "assistant",
        "content": msg.content or "",
        "tool_calls": [
            {"id": tc.id, "type": "function",
             "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
            for tc in msg.tool_calls
        ],
    }


def _parse_args(raw: str) -> tuple[dict, str]:
    """模型偶尔会输出不合法 JSON（参数幻觉），解析失败要作为错误回给模型而不是崩掉。"""
    try:
        return json.loads(raw or "{}"), ""
    except json.JSONDecodeError as e:
        return {}, f"参数不是合法 JSON：{e}"


def _closing_answer(messages: list[dict], max_steps: int) -> str:
    """步数耗尽时的收尾：不带工具再问一次，只让它基于已有观察作答，不要白跑。"""
    closing = messages + [{"role": "user", "content":
                           f"（系统提示）工具调用次数已用完（{max_steps} 次）。"
                           "请仅根据上面已有的计算结果给出答案，不要再调用工具。"}]
    try:
        msg, _usage = llm_client.chat(closing, tools=None)
        return (msg.content or "").strip()
    except Exception as e:
        return f"（已达最大步数 {max_steps}，且收尾回答失败：{type(e).__name__}）"


def _finish(traj: dict, answer: str, started: float, emit: Emit) -> dict:
    """统一收尾：填统计字段并推 final 事件。"""
    traj["final_answer"] = (answer or "").strip()
    traj["total_ms"] = int((time.perf_counter() - started) * 1000)
    traj["step_count"] = len(traj["steps"])
    traj["error_count"] = sum(1 for s in traj["steps"] if not s["ok"])
    emit({"type": "final", "trajectory": traj})
    return traj


async def run_agent(question: str, provider: CalculatorProvider | None = None,
                    *, max_steps: int = 8, emit: Emit | None = None) -> dict:
    """跑一次完整的计算问答，返回统一结构的轨迹 dict（前端与 CLI 共用）。"""
    provider = provider or CalculatorProvider()
    emit = emit or _noop
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question}]
    spec = provider.openai_tools()
    traj = {"question": question, "mode": provider.name, "steps": [], "final_answer": "",
            "total_ms": 0, "total_tokens": {}}
    started = time.perf_counter()
    tokens = {"prompt": 0, "completion": 0}

    emit({"type": "start", "mode": provider.name, "question": question,
          "tools": [t["function"]["name"] for t in spec]})

    async def exec_one(tc, step_no: int, thought: str) -> None:
        """执行一次工具调用并回填观察。"""
        name, raw = tc.function.name, tc.function.arguments or "{}"
        args, parse_err = _parse_args(raw)
        emit({"type": "tool_start", "step": step_no, "tool": name, "args": args})
        if parse_err:
            res = {"ok": False, "content": parse_err, "error_type": "exec_error", "latency_ms": 0}
        else:
            _print_json(f"工具请求（step {step_no}）", {"tool": name, "args": args})
            res = await provider.call(name, args)
            _print_json(f"工具返回（step {step_no}）", res)
        step = {"step": step_no, "thought": thought, "tool": name, "args": args,
                "observation": res.get("content", ""), "ok": bool(res.get("ok")),
                "error_type": res.get("error_type"), "latency_ms": res.get("latency_ms", 0)}
        traj["steps"].append(step)
        emit({"type": "step", "step": step})
        messages.append({"role": "tool", "tool_call_id": tc.id, "content": res.get("content", "")})

    step_no = 0
    while step_no < max_steps:
        _print_json(f"LLM 请求（第 {step_no + 1} 轮）", {"messages": messages, "tools": spec})
        msg, usage = llm_client.chat(messages, tools=spec)
        tokens["prompt"] += usage["prompt"]
        tokens["completion"] += usage["completion"]
        _print_json("LLM 返回", {"content": msg.content, "usage": usage,
                     "tool_calls": [{"name": tc.function.name, "arguments": tc.function.arguments}
                                    for tc in (getattr(msg, "tool_calls", None) or [])]})

        if not getattr(msg, "tool_calls", None):
            break  # 没有工具调用 = 模型认为可以收尾了

        thought = (msg.content or "").strip()
        messages.append(_assistant_msg(msg))
        for tc in msg.tool_calls:
            step_no += 1
            await exec_one(tc, step_no, thought)

    traj["total_tokens"] = tokens
    if step_no >= max_steps:  # 步数用尽：再给一次「只准说话、不准调工具」的收尾机会
        return _finish(traj, _closing_answer(messages, max_steps), started, emit)
    return _finish(traj, msg.content, started, emit)
