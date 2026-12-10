"""
计算器 Agent：模型决定调不调、传什么表达式；数字由 calculate 函数算出。

循环与 week9 相同：问模型 → 若有 tool_calls 就执行 → 把观察回填 → 再问。
没有 tool_calls 就是收尾。
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable

from calc_tool import TOOL_SPEC, dispatch
from llm_client import chat

SYSTEM_PROMPT = """你是一名计算助手。

工作原则：
1. 凡是需要得出具体数字的加减乘除、乘方、百分比、多步运算，必须调用 calculate，禁止心算。
2. 把完整表达式放进 expression，一次算完更好；如果题目分步，也可以多次调用。
3. 工具返回失败时，如实说明原因，不要编造数字。
4. 回答时引用工具给出的精确结果，不要改写数字。
5. 当前最多允许 {max_steps} 步工具调用。"""

Emit = Callable[[dict], None]


def _noop(_event: dict) -> None:
    pass


@dataclass
class Step:
    step: int
    thought: str = ""
    tool: str = ""
    args: dict[str, Any] = field(default_factory=dict)
    observation: str = ""
    ok: bool = True
    error_type: str | None = None
    latency_ms: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Trajectory:
    question: str
    mode: str
    steps: list[Step] = field(default_factory=list)
    final_answer: str = ""
    total_ms: int = 0
    total_tokens: dict[str, int] = field(default_factory=dict)

    def add(self, step: Step) -> None:
        self.steps.append(step)

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "mode": self.mode,
            "steps": [s.to_dict() for s in self.steps],
            "final_answer": self.final_answer,
            "total_ms": self.total_ms,
            "total_tokens": self.total_tokens,
            "step_count": len(self.steps),
            "error_count": sum(1 for s in self.steps if not s.ok),
        }


def run_agent(
    question: str,
    *,
    use_tools: bool = True,
    max_steps: int = 6,
    emit: Emit | None = None,
) -> Trajectory:
    emit = emit or _noop
    mode = "calculator" if use_tools else "no_tools"
    traj = Trajectory(question=question, mode=mode)
    started = time.perf_counter()

    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT.format(max_steps=max_steps)},
        {"role": "user", "content": question},
    ]
    tools = [TOOL_SPEC] if use_tools else None
    emit({
        "type": "start",
        "mode": mode,
        "question": question,
        "tools": ["calculate"] if use_tools else [],
    })

    step_no = 0
    last_usage = {"prompt": 0, "completion": 0}
    while step_no < max_steps:
        msg, usage = chat(messages, tools=tools)
        last_usage = usage
        tool_calls = getattr(msg, "tool_calls", None)
        if not tool_calls:
            traj.final_answer = (msg.content or "").strip()
            traj.total_ms = int((time.perf_counter() - started) * 1000)
            traj.total_tokens = usage
            emit({"type": "final", "trajectory": traj.to_dict()})
            return traj

        if not use_tools:
            traj.final_answer = (msg.content or "").strip() or "当前没有可用工具。"
            traj.total_ms = int((time.perf_counter() - started) * 1000)
            emit({"type": "final", "trajectory": traj.to_dict()})
            return traj

        messages.append({
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in tool_calls
            ],
        })

        for tc in tool_calls:
            step_no += 1
            name = tc.function.name
            raw_args = tc.function.arguments or "{}"
            try:
                args = json.loads(raw_args)
                parse_err = ""
            except json.JSONDecodeError as e:
                args = {}
                parse_err = f"【计算】参数不是合法 JSON：{e}。请按 schema 重发。不要编造结果。"

            emit({"type": "tool_start", "step": step_no, "tool": name, "args": args})

            if parse_err:
                res = {"ok": False, "content": parse_err, "error_type": "exec_error", "latency_ms": 0}
            else:
                res = dispatch(name, args)

            step = Step(
                step=step_no,
                thought=(msg.content or "").strip(),
                tool=name,
                args=args,
                observation=res.get("content", ""),
                ok=bool(res.get("ok")),
                error_type=res.get("error_type"),
                latency_ms=int(res.get("latency_ms") or 0),
            )
            traj.add(step)
            emit({"type": "step", "step": step.to_dict()})
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": res.get("content", ""),
            })

        if step_no >= max_steps:
            break

    closing = messages + [{
        "role": "user",
        "content": (
            f"（系统提示）工具调用次数已用完（{step_no}/{max_steps}）。"
            "请仅根据已经拿到的计算结果回答；拿不到的部分明确说拿不到，不要编造。"
        ),
    }]
    try:
        msg, usage = chat(closing, tools=None)
        last_usage = usage
        traj.final_answer = (msg.content or "").strip() or f"（已达到最大步数 {max_steps}）"
    except Exception as e:
        traj.final_answer = f"（已达到最大步数 {max_steps}，收尾失败：{type(e).__name__}）"

    traj.total_ms = int((time.perf_counter() - started) * 1000)
    traj.total_tokens = last_usage
    emit({"type": "final", "trajectory": traj.to_dict()})
    return traj
