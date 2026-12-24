"""
ReAct 主循环（改自 week11-记忆与技能/code/harness/react.py）。

循环负责「问模型 → 解析动作 → 执行工具 → 回填观察 → 再问」；
Provider 负责「工具怎么暴露给模型」和「一次调用怎么执行」。
这样换工具接入方式（进程内函数 / 子进程 / MCP）不用改这段循环。

本作业做的裁剪：去掉多轮账本快照与记忆注入，只保留
「每轮向 ContextManager 要一份 messages」这一条关键结构——
技能索引正是从这里常驻进 system 的。
"""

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


async def run_agent(question: str, provider: ToolProvider, *, max_steps: int = 8,
                    emit: Emit | None = None, history: list[Turn] | None = None,
                    context: ContextManager | None = None, memory_block: str = "",
                    skills_index: str = "", system_prompt: str | None = None) -> Trajectory:
    """跑一次完整的 Agent 问答。

    emit 是给演示用的回调：每完成一步就推一次事件，而不是等整条轨迹跑完才返回。
    后四个参数都是可选的（不传就是不带技能索引、不压缩的最简循环）：
      history    之前几轮的消息（多轮面试续接时由调用方传入）
      context    上下文管理器；不传就用 64k + 不压缩
      memory_block / skills_index  由 skills.registry 生成的注入块
    """
    emit = emit or _noop
    traj = Trajectory(question=question, mode=provider.name)
    started = time.perf_counter()

    cm = context or ContextManager(budget=64_000)
    system_text = system_prompt or default_system_prompt(max_steps)
    tools = provider.openai_tools()

    turns: list[Turn] = list(history or [])
    turns.append(Turn(role="user", content=question))

    emit({"type": "start", "mode": provider.name, "question": question,
          "tools": [t.get("function", {}).get("name", t.get("name")) for t in tools],
          "budget": cm.budget, "strategy": cm.strategy})

    step_no = 0

    while step_no < max_steps:
        # 每轮重新组装：历史可能被压缩。「拼 messages」只在 ContextManager 一处实现。
        messages, ledger = cm.build(system=system_text, tools=tools,
                                    skills_index=skills_index, memory_block=memory_block,
                                    history=turns)
        traj.ledger = ledger.to_dict()
        emit({"type": "context", "ledger": ledger.to_dict()})
        if ledger.compacted:
            emit({"type": "compaction", "actions": ledger.actions})

        try:
            msg, usage = llm_client.chat(messages, tools=tools)
        except Exception as e:
            # 调用失败时把到目前为止的消息挂到异常上：
            # 调用方可以先把这些（真实发生过的调用与返回）写进记录，再报告失败。
            e.partial_turns = turns
            raise

        tool_calls = getattr(msg, "tool_calls", None)
        if not tool_calls:
            # 没有工具调用 = 模型认为可以收尾了
            traj.final_answer = (msg.content or "").strip()
            # 最终回答也要进历史：下一轮模型才看得到「上一轮自己问了什么」。
            if traj.final_answer:
                turns.append(Turn(role="assistant", content=traj.final_answer))
            traj.total_ms = int((time.perf_counter() - started) * 1000)
            traj.total_tokens = usage
            traj.turns = _dump_turns(turns)
            traj.raw_turns = turns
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

        for tc in tool_calls:
            step_no += 1
            name = tc.function.name
            raw_args = tc.function.arguments or "{}"

            # 参数解析失败本身就是一种「参数幻觉」：模型偶尔会输出不合法 JSON
            try:
                args = json.loads(raw_args)
                parse_err = ""
            except json.JSONDecodeError as e:
                args = {}
                parse_err = f"参数不是合法 JSON：{e}"

            emit({"type": "tool_start", "step": step_no, "tool": name, "args": args})

            if parse_err:
                res = {"ok": False, "content": parse_err, "error_type": "exec_error", "latency_ms": 0}
            else:
                res = await provider.call(name, args)

            step = Step(step=step_no, thought=(msg.content or "").strip(), tool=name,
                        args=args, observation=res.get("content", ""), ok=bool(res.get("ok")),
                        error_type=res.get("error_type"),
                        latency_ms=int(res.get("latency_ms") or 0), tokens=usage)
            traj.add(step)
            emit({"type": "step", "step": step.to_dict()})

            turns.append(Turn(role="tool", content=res.get("content", ""),
                              kind="tool_result", tool_name=name, tool_call_id=tc.id))

        if step_no >= max_steps:
            break

    # 步数用尽：不给模型收尾的机会就白跑了。再给它一次「只准说话、不准调工具」的机会。
    messages, _ = cm.build(system=system_text, tools=tools, skills_index=skills_index,
                           memory_block=memory_block, history=turns)
    traj.final_answer = _forced_summary(messages, step_no, max_steps)
    if traj.final_answer:
        turns.append(Turn(role="assistant", content=traj.final_answer))
    traj.total_ms = int((time.perf_counter() - started) * 1000)
    traj.turns = _dump_turns(turns)
    traj.raw_turns = turns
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
