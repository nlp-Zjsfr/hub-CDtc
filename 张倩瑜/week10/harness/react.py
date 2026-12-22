"""ReAct 循环。工具只有检索和图。"""

from __future__ import annotations

import json
import time
from typing import Callable, Protocol

from common import llm_client
from common.trajectory import Step, Trajectory

SYSTEM_PROMPT = """你是信用风险和市场风险的监管问答助手。语料是已经下载的 Basel CRE/MAR 章节、BCBS d457 出版页，以及 OSFI CAR 2026 第 4、第 5 章。

工具只有两个：
1. search_regulation：一个数字、一个定义、某一段原文。query 用英文术语。
2. query_graph：多跳、组件全集、哪个版本在生效、某条关系在不在。op 用 chain、components、timeline、exists。

规则：
1. 问「一共有哪几块」「中间经过谁」「哪一版今天生效」「有没有这条关系」时用 query_graph，不要只靠检索的前几段下结论。
2. 问风险权重、转换系数、分位数、某一句怎么写时用 search_regulation。
3. 回答里的数字、章节号、关系名必须出现在工具返回里。返回里没有的边不要写。
4. query_graph 说「没有这条边」时，就说图里没有这条边。不要改写成「原文从未提到」。
5. search_regulation 的 empty 是没检索到，不是关系不存在。
6. CRE50 的标题以工具返回为准。表外项目的信用转换系数在 CRE20，不在 CRE50。
7. 不把检索片段或图上的关系写成这家银行已经满足资本要求，也不预测盈亏。
8. 同一组参数失败两次就停，向用户说明失败。
9. 最多 {max_steps} 次工具调用。

今天是 {today}。比较版本时 as_of 用今天。"""


class ToolProvider(Protocol):
    name: str

    def openai_tools(self) -> list[dict]:
        ...

    async def call(self, tool_name: str, args: dict) -> dict:
        ...


Emit = Callable[[dict], None]


def _noop(_event: dict) -> None:
    pass


class NoToolProvider:
    name = "no_tools"

    def openai_tools(self) -> list[dict]:
        return []

    async def call(self, tool_name: str, args: dict) -> dict:
        return {
            "ok": False,
            "content": "【工具·调用失败】当前模式没有注册工具。\n下一步：改用 function_call。",
            "error_type": "exec_error",
            "latency_ms": 0,
        }


async def run_agent(question: str, provider: ToolProvider, *, max_steps: int = 6, emit: Emit | None = None) -> Trajectory:
    emit = emit or _noop
    traj = Trajectory(question=question, mode=provider.name)
    started = time.perf_counter()
    from datetime import datetime
    today = datetime.now().strftime("%Y-%m-%d")
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT.format(max_steps=max_steps, today=today)},
        {"role": "user", "content": question},
    ]
    tools = provider.openai_tools()
    emit({"type": "start", "mode": provider.name, "question": question})
    step_no = 0
    while step_no < max_steps:
        msg, usage = llm_client.chat(messages, tools=tools or None)
        tool_calls = getattr(msg, "tool_calls", None) or []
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
                args = json.loads(raw_args) if raw_args else {}
                parse_err = ""
            except json.JSONDecodeError as exc:
                args = {}
                parse_err = f"【参数错误】{name} 的参数不是合法 JSON：{exc}。"
            emit({"type": "tool_start", "step": step_no, "tool": name, "args": args})
            if parse_err:
                res = {"ok": False, "content": parse_err, "error_type": "exec_error", "latency_ms": 0}
            else:
                res = await provider.call(name, args if isinstance(args, dict) else {})
            step = Step(
                step=step_no,
                thought=(msg.content or "").strip(),
                tool=name,
                args=args if isinstance(args, dict) else {"_raw": raw_args},
                observation=res.get("content", ""),
                ok=bool(res.get("ok")),
                error_type=res.get("error_type"),
                latency_ms=int(res.get("latency_ms") or 0),
                tokens=usage,
            )
            traj.add(step)
            emit({"type": "step", "step": step.to_dict()})
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": res.get("content", "")})
            if step_no >= max_steps:
                break
        if step_no >= max_steps:
            break
    traj.final_answer = _forced_summary(messages, step_no, max_steps)
    traj.total_ms = int((time.perf_counter() - started) * 1000)
    emit({"type": "final", "trajectory": traj.to_dict()})
    return traj


def _forced_summary(messages: list[dict], step_no: int, max_steps: int) -> str:
    closing = messages + [{
        "role": "user",
        "content": (
            f"（系统提示）工具调用次数已用完（{step_no}/{max_steps}）。"
            "只根据已经返回的观察作答。没返回的数字和边写明没有，不要编造。"
        ),
    }]
    try:
        msg, _usage = llm_client.chat(closing, tools=None)
        text = (msg.content or "").strip()
        if text:
            return text
    except Exception as exc:
        return f"（已达到最大工具调用步数 {max_steps}，收尾失败：{type(exc).__name__}）"
    return f"（已达到最大工具调用步数 {max_steps}，没有生成回答。）"
