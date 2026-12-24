"""
文档口径 Agent。

循环：问模型 → 执行工具 → 回填观察 → 再问。
和 week9 / week10 作业同一套 Function Call 循环；多出来的是技能加载：
  索引常驻，命中 triggers 后才把 SKILL.md 正文拼进 system。
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Any, Callable

from llm_client import chat
from registry import dispatch, get_openai_tools, tool_names
from skill_registry import index_block, load, match

_WEEKDAYS = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")

SYSTEM_PROMPT = """你是 QMM 文档助手，只能根据工具读到的文档回答口径、出处和待确认项。

今天是 {today}（{weekday}）。

工作原则：
1. 任何口径、分子分母、筛选条件、接口名，都必须来自 search_doc / read_doc 的返回，禁止凭记忆补全。
2. 先定位模块和文档，再读原文。search_doc 的片段只用于决定下一步读哪份文件。
3. 工具失败或没有命中时，如实说查不到，不要编造文档内容。
4. 回答必须带文件路径。文档没写的内容写「文档未给出」。
5. 当前最多允许 {max_steps} 步工具调用，优先用最少步骤解决问题。
{skill_block}"""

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
    skills_hit: list[str] = field(default_factory=list)
    skill_body_loaded: bool = False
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
            "skills_hit": self.skills_hit,
            "skill_body_loaded": self.skill_body_loaded,
            "steps": [s.to_dict() for s in self.steps],
            "final_answer": self.final_answer,
            "total_ms": self.total_ms,
            "total_tokens": self.total_tokens,
            "step_count": len(self.steps),
            "error_count": sum(1 for s in self.steps if not s.ok),
        }


def build_skill_block(question: str, *, use_skills: bool, load_body: bool) -> tuple[str, list[str], bool]:
    if not use_skills:
        return "", [], False
    parts = [index_block()]
    hits = match(question) if load_body else []
    loaded = False
    if hits:
        bodies = [f"【技能正文：{n}】\n{load(n)}" for n in hits if load(n)]
        if bodies:
            parts.append("\n\n".join(bodies))
            loaded = True
    return "\n\n" + "\n\n".join(p for p in parts if p), hits, loaded


def run_agent(
    question: str,
    *,
    use_tools: bool = True,
    use_skills: bool = True,
    load_skill_body: bool = True,
    max_steps: int = 8,
    emit: Emit | None = None,
) -> Trajectory:
    emit = emit or _noop
    if use_skills and load_skill_body:
        mode = "skill_on"
    elif use_skills:
        mode = "skill_index_only"
    else:
        mode = "skill_off"
    traj = Trajectory(question=question, mode=mode)
    started = time.perf_counter()

    skill_block, hits, loaded = build_skill_block(
        question, use_skills=use_skills, load_body=load_skill_body
    )
    traj.skills_hit = hits
    traj.skill_body_loaded = loaded

    today = date.today()
    system = SYSTEM_PROMPT.format(
        today=today.isoformat(),
        weekday=_WEEKDAYS[today.weekday()],
        max_steps=max_steps,
        skill_block=skill_block,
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
        "skills_hit": hits,
        "skill_body_loaded": loaded,
        "skill_index": bool(use_skills),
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
                parse_err = f"参数不是合法 JSON：{e}。请按 schema 重发。不要编造结果。"

            emit({"type": "tool_start", "step": step_no, "tool": name, "args": args})
            if parse_err:
                res = {
                    "ok": False,
                    "content": parse_err,
                    "error_type": "exec_error",
                    "latency_ms": 0,
                }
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
            "请仅根据已经拿到的工具结果回答；拿不到的部分明确说拿不到，不要编造。"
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
