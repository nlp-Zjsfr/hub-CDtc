"""
ReAct 主循环（改自 week11作业/harness/react.py，为「派发 subagent」做两处改动）。

循环负责「问模型 → 解析动作 → 执行工具 → 回填观察 → 再问」；
Provider 负责「工具怎么暴露给模型」和「一次调用怎么执行」。
换工具接入方式（进程内函数 / 子进程 / MCP / **subagent 派发**）都不用改这段循环。

相对 week11 的两处改动：

  1. **同一轮的多个工具调用并发执行**（asyncio.gather）。
     week11 是 `for tc in tool_calls: await call(...)`，一个接一个。
     这周要演示「一次并行派发多个 subagent」，串行会把总耗时变成求和；
     并发执行后，总耗时是最慢那个 subagent 的时间。
     只读类工具（取数 / 派发）并发是安全的；带副作用的工具才需要串行。

  2. **模型调用走 `asyncio.to_thread`**。
     `llm_client.chat` 是同步阻塞调用，直接 await 会卡住事件循环，
     上面那个 gather 就退化成串行。放进线程里，多个 subagent 的模型调用
     才能真正在不同线程上跑起来。

派发本身不在这个循环里实现——它只是「又一个 Provider」。循环依旧只认
ToolProvider 的 `openai_tools()` 与 `call()` 两个方法（见 agents/dispatch.py）。
"""

import asyncio
import json
import time
from datetime import datetime
from typing import Callable, Protocol

from common import llm_client
from common.trajectory import Step, Trajectory
from harness.context import ContextManager, Turn

DEFAULT_SYSTEM = """你是一个可以用工具查资料的助手。

今天是 {today}（{weekday}）。涉及文件里的具体内容时必须调用工具读取，
绝不凭记忆或推测回答；工具返回失败时如实说明，不要编造。

当前最多允许 {max_steps} 步工具调用，请优先用最少步骤解决问题。"""


class ToolProvider(Protocol):
    """工具接入方的契约。循环只认这两个方法。"""

    name: str

    def openai_tools(self) -> list[dict]:
        """返回给模型的工具 schema（OpenAI tools 格式）。"""
        ...

    async def call(self, tool_name: str, args: dict) -> dict:
        """执行一次工具调用，返回 {ok, content, error_type, latency_ms}。"""
        ...


Emit = Callable[[dict], None]


def _noop(_event: dict) -> None:
    pass


def default_system_prompt(max_steps: int = 8) -> str:
    now = datetime.now()
    weekdays = "一二三四五六日"
    return DEFAULT_SYSTEM.format(
        max_steps=max_steps,
        today=now.strftime("%Y-%m-%d"),
        weekday="星期" + weekdays[now.weekday()],
    )


async def _ask_model(messages: list[dict], tools: list[dict] | None):
    """把同步的 llm_client.chat 放进线程，让多个实例能并发跑。"""
    return await asyncio.to_thread(llm_client.chat, messages, tools)


def _parse_args(tc) -> tuple[dict, str]:
    """解析一次工具调用的参数。返回 (args, err) —— err 非空表示参数不是合法 JSON。"""
    raw = getattr(tc.function, "arguments", None) or "{}"
    try:
        return json.loads(raw), ""
    except json.JSONDecodeError as e:
        return {}, f"参数不是合法 JSON：{e}"


async def _invoke(provider: ToolProvider, tc, args: dict, parse_err: str) -> dict:
    """执行一次工具调用。参数解析失败本身就是一种「参数幻觉」，转成结构化失败。"""
    if parse_err:
        return {"ok": False, "content": parse_err, "error_type": "exec_error", "latency_ms": 0}
    return await provider.call(tc.function.name, args)


async def run_agent(question: str, provider: ToolProvider, *, max_steps: int = 8,
                    emit: Emit | None = None, history: list[Turn] | None = None,
                    context: ContextManager | None = None,
                    agents_index: str = "", system_prompt: str | None = None) -> Trajectory:
    """跑一次完整的 Agent 问答。

    emit 是给演示用的回调：每完成一步就推一次事件，而不是等整条轨迹跑完才返回。
    三个可选参数（不传就是不带 agents 索引、不压缩的最简循环）：
      history       之前几轮的消息（多轮续接时由调用方传入）
      context       上下文管理器；不传就用 64k + 不压缩。
                    **每个 subagent 用一份独立的 context —— 这就是上下文隔离的落点。**
      agents_index  由 agents.registry 生成的「可派发 subagent」索引，常驻 system
      system_prompt 覆盖默认人设（主 agent 与每个 subagent 各自一份）
    """
    emit = emit or _noop
    traj = Trajectory(question=question, mode=provider.name)
    started = time.perf_counter()

    cm = context or ContextManager(budget=64_000)
    system_text = system_prompt or default_system_prompt(max_steps)
    tools = provider.openai_tools()

    turns: list[Turn] = list(history or [])
    turns.append(Turn(role="user", content=question))

    # 主循环自己记录派发过哪些 subagent（subagent 的 Provider 也会回填到 step.sub）。
    # 注意不能写成 `getattr(...) or []`：Provider 的 subagents 初始是空列表，
    # 空列表为假值，`or` 会新建一个空列表，之后 provider 追加的记录就丢了。
    subagents = getattr(provider, "subagents", None)
    if subagents is None:
        subagents = []

    emit({"type": "start", "mode": provider.name, "question": question,
          "tools": [t.get("function", {}).get("name", t.get("name")) for t in tools],
          "budget": cm.budget, "strategy": cm.strategy})

    step_no = 0

    while step_no < max_steps:
        # 每轮重新组装：历史可能被压缩。「拼 messages」只在 ContextManager 一处实现。
        messages, ledger = cm.build(system=system_text, tools=tools,
                                    agents_index=agents_index, history=turns)
        traj.ledger = ledger.to_dict()
        emit({"type": "context", "ledger": ledger.to_dict()})
        if ledger.compacted:
            emit({"type": "compaction", "actions": ledger.actions})

        try:
            msg, usage = await _ask_model(messages, tools)
        except Exception as e:
            # 调用失败时把到目前为止的消息挂到异常上，调用方可以先存档再报告失败。
            e.partial_turns = turns
            raise

        tool_calls = getattr(msg, "tool_calls", None)
        if not tool_calls:
            # 没有工具调用 = 模型认为可以收尾了
            traj.final_answer = (msg.content or "").strip()
            if traj.final_answer:
                turns.append(Turn(role="assistant", content=traj.final_answer))
            traj.total_ms = int((time.perf_counter() - started) * 1000)
            traj.total_tokens = usage
            traj.turns = _dump_turns(turns)
            traj.raw_turns = turns
            traj.subagents = subagents
            emit({"type": "final", "trajectory": traj.to_dict()})
            return traj

        # 一条 assistant 消息里可能带多个工具调用：先把整条回填一次，
        # 再逐条追加 tool 结果；否则消息序列不合法，下一次请求会 400。
        turns.append(Turn(
            role="assistant",
            content=msg.content or "",
            tool_calls=[
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                for tc in tool_calls
            ],
        ))

        # 先解析参数、发 tool_start 事件，再并发执行。参数解析只做一次。
        parsed = [(tc, *_parse_args(tc)) for tc in tool_calls]
        for i, (tc, args, _err) in enumerate(parsed):
            emit({"type": "tool_start", "step": step_no + i + 1,
                  "tool": tc.function.name, "args": args})

        results = await asyncio.gather(
            *[_invoke(provider, tc, args, err) for tc, args, err in parsed]
        )

        for (tc, args, _err), res in zip(parsed, results):
            step_no += 1
            name = tc.function.name
            step = Step(step=step_no, thought=(msg.content or "").strip(), tool=name,
                        args=args, observation=res.get("content", ""), ok=bool(res.get("ok")),
                        error_type=res.get("error_type"),
                        latency_ms=int(res.get("latency_ms") or 0), tokens=usage,
                        agent=res.get("agent", ""), sub=res.get("sub"))
            traj.add(step)
            emit({"type": "step", "step": step.to_dict()})

            turns.append(Turn(role="tool", content=res.get("content", ""),
                              kind="tool_result", tool_name=name, tool_call_id=tc.id))

        if step_no >= max_steps:
            break

    # 步数用尽：再给模型一次「只准说话、不准调工具」的机会，把已有观察整理成答案。
    messages, _ = cm.build(system=system_text, tools=tools, agents_index=agents_index,
                           history=turns)
    traj.final_answer = _forced_summary(messages, step_no, max_steps)
    if traj.final_answer:
        turns.append(Turn(role="assistant", content=traj.final_answer))
    traj.total_ms = int((time.perf_counter() - started) * 1000)
    traj.turns = _dump_turns(turns)
    traj.raw_turns = turns
    traj.subagents = subagents
    emit({"type": "final", "trajectory": traj.to_dict()})
    return traj


def _dump_turns(turns: list[Turn]) -> list[dict]:
    """把消息序列压成可存盘的形状（去掉 tool_calls 的 id 等一次性字段）。"""
    return [{"role": t.role, "content": t.content, "kind": t.kind, "tool_name": t.tool_name}
            for t in turns]


def _forced_summary(messages: list[dict], step_no: int, max_steps: int) -> str:
    """步数耗尽后的收尾调用：不带工具，只让它总结已有观察。"""
    closing = messages + [{
        "role": "user",
        "content": (
            f"（系统）工具调用次数已用完（{step_no}/{max_steps}）。"
            "请仅根据上面已经拿到的信息作答；拿不到的部分明确说拿不到，不要编造。"
            "不要再请求调用工具。"
        ),
    }]
    try:
        msg, _usage = llm_client.chat(closing, tools=None)
        text = (msg.content or "").strip()
        if text:
            return text
    except Exception as e:
        return f"（已达到最大工具调用步数 {max_steps}，且收尾回答失败：{type(e).__name__}）"
    return f"（已达到最大工具调用步数 {max_steps}，且未能生成回答。）"
