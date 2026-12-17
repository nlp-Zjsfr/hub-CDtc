"""
联网搜索 Agent：模型决定调不调工具、传什么参数；搜索/换算由工具执行。

循环：问模型 → 若有 tool_calls 就执行 → 把观察回填 → 再问。
没有 tool_calls 就是收尾。
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Any, Callable

from llm_client import chat
from registry import dispatch, get_openai_tools, tool_names

_WEEKDAYS = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")

SYSTEM_PROMPT = """你是一名可联网的研究助手，可以使用工具获取真实信息。

今天是 {today}（{weekday}）。用户说「最近」「今天」这类相对时间时，
先按上面的日期理解，再决定要不要搜索。

工作原则：
1. 需要最新信息、公开事实、新闻或出处时，必须调用 web_search；必要时再用 fetch_url 读链接。
2. 需要单位换算（英里↔公里、华氏↔摄氏、磅↔千克等）时，必须调用 unit_convert，禁止心算。
3. 工具返回失败或为空时，如实说明查不到，不要编造网页内容或数字。
4. 回答时写明来源（标题 + 链接，或换算工具给出的精确结果）。
5. 需要多个信息时分步调用，每一步只做一件事；同一调用连续失败两次就换参数或停。
6. 当前最多允许 {max_steps} 步工具调用，优先用最少步骤解决问题。"""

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
    max_steps: int = 8,
    emit: Emit | None = None,
) -> Trajectory:
    emit = emit or _noop
    mode = "web_agent" if use_tools else "no_tools"
    traj = Trajectory(question=question, mode=mode)
    started = time.perf_counter()

    today = date.today()
    system = SYSTEM_PROMPT.format(
        today=today.isoformat(),
        weekday=_WEEKDAYS[today.weekday()],
        max_steps=max_steps,
    )
    messages: list[dict] = [
        {"role": "system", "content": system},
        {"role": "user", "content": question},
    ]
    tools = get_openai_tools() if use_tools else None
    emit({
        "type": "start",
        "mode": mode,
        "question": question,
        "tools": tool_names() if use_tools else [],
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
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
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
                parse_err = (
                    f"参数不是合法 JSON：{e}。请按 schema 重发。不要编造结果。"
                )

            emit({"type": "tool_start", "step": step_no, "tool": name, "args": args})

            if parse_err:
                res = {
                    "ok": False,
                    "content": parse_err,
                    "error_type": "exec_error",
                    "latency_ms": 0,
                }
            else:
                # 搜索时把用户原问题带上，利于意图理解（模型未传时兜底）
                if name == "web_search" and "ori_question" not in args:
                    args = {**args, "ori_question": question}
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
            "请仅根据已经拿到的工具结果回答；拿不到的部分明确说拿不到，不要编造。"
        ),
    }]
    try:
        msg, usage = chat(closing, tools=None)
        last_usage = usage
        traj.final_answer = (msg.content or "").strip() or f"（已达到最大步数 {max_steps}）"
    except Exception as e:
        traj.final_answer = (
            f"（已达到最大步数 {max_steps}，收尾失败：{type(e).__name__}）"
        )

    traj.total_ms = int((time.perf_counter() - started) * 1000)
    traj.total_tokens = last_usage
    emit({"type": "final", "trajectory": traj.to_dict()})
    return traj
