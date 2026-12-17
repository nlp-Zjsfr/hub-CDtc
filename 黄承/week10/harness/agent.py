"""
ReAct 主循环：Agent 的「大脑」与「工具的接入方式」在这里解耦。

循环只做一件事：问模型 → 解析它要调什么工具 → 执行 → 把观察回填 → 再问，
直到模型不再要求调用工具（给出最终回答）或步数用尽。

至于工具「怎么暴露给模型」和「一次调用怎么落地」，交给 ToolProvider：
  · Function Call：进程内函数，schema 由服务端约束
  · CLI：拼命令行、起子进程，schema 帮不上忙
  · MCP：跨进程协议，工具由 server 声明
换一个 Provider，同一段循环就能驱动完全不同的接入方式。
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from typing import Callable, Protocol

from common import llm_client
from common.trajectory import Step, Trajectory

WEEKDAY_CN = "一二三四五六日"

SYSTEM_PROMPT = """你是一名联网调研助手。你自己的知识是截止到训练时的旧知识，
对「最新消息、实时数据、具体事实」并不可靠，必须通过工具去查。

今天是 {today}（{weekday}）。用户说「今天 / 最近 / 今年 / 上个月」时，
先用 get_current_time 确认当前日期，再换算成具体日期去搜索——
你无法从记忆里知道今天是几号。

工作原则：
1. 只要问题涉及事实或时效信息，先 web_search；不要凭记忆给出结论。
2. 搜索摘要往往不够：需要具体数字、日期、原话时，用 fetch_page 打开链接读正文。
3. 回答必须给出可核验的来源（标题 + URL）。查不到就明确说「没找到」，
   绝不编造数据、链接或引文。
4. 把数字交给 calculate 计算，不要心算长算式。
5. 同一个工具连续失败两次就换关键词或换工具，不要原样重试。
6. 工具报错时如实说明是工具/网络的问题，不要用猜测填充。
7. 最多允许 {max_steps} 步工具调用，请用尽量少的步骤解决问题。"""


class ToolProvider(Protocol):
    """工具接入方的契约。三种模式各实现一次，循环只认这两个方法。"""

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


class NoToolProvider:
    """
    不给任何工具的对照实现（「纯靠模型自己」的基线）。

    它的价值是把曲线画出起点：同一个模型、同一个问题，不接工具能答成什么样。
    没有这个对照，「接了工具提升多少」就无从谈起。
    """

    name = "no_tools"

    def openai_tools(self) -> list[dict]:
        return []

    async def call(self, tool_name: str, args: dict) -> dict:
        return {"ok": False, "content": "当前没有可用工具",
                "error_type": "exec_error", "latency_ms": 0}


async def run_agent(
    question: str,
    provider: ToolProvider,
    *,
    max_steps: int = 8,
    emit: Emit | None = None,
) -> Trajectory:
    """
    跑一次完整的 Agent 问答。

    emit 是给前端的回调：每完成一步就推一次事件，而不是等整条轨迹跑完才返回。
    现场演示时「看着它一步步查」和「最后蹦出一个 JSON」是完全不同的观感。
    """
    emit = emit or _noop
    traj = Trajectory(question=question, mode=provider.name)
    started = time.perf_counter()

    now = datetime.now()
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT.format(
            max_steps=max_steps,
            today=now.strftime("%Y-%m-%d"),
            weekday="星期" + WEEKDAY_CN[now.weekday()],
        )},
        {"role": "user", "content": question},
    ]
    tools = provider.openai_tools()

    emit({"type": "start", "mode": provider.name, "question": question,
          "tools": [t.get("function", {}).get("name", t.get("name")) for t in tools]})

    step_no = 0
    while step_no < max_steps:
        msg, usage = llm_client.chat(messages, tools=tools)

        tool_calls = getattr(msg, "tool_calls", None)
        if not tool_calls:
            # 没有工具调用 = 模型认为可以收尾了
            traj.final_answer = (msg.content or "").strip()
            traj.total_ms = int((time.perf_counter() - started) * 1000)
            traj.total_tokens = usage
            emit({"type": "final", "trajectory": traj.to_dict()})
            return traj

        # 一条 assistant 消息可能带多个 tool_call，必须整体回填一次，
        # 再逐条追加 tool 结果；否则消息序列不合法，下一次请求会 400。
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

            # 参数不是合法 JSON 本身就是一种「参数幻觉」，单独识别出来，
            # 不要让它伪装成工具执行失败。
            try:
                args = json.loads(raw_args)
                parse_err = ""
            except json.JSONDecodeError as exc:
                args, parse_err = {}, f"参数不是合法 JSON：{exc}"

            emit({"type": "tool_start", "step": step_no, "tool": name,
                  "args": args, "raw_args": raw_args})

            if parse_err:
                res = {"ok": False, "content": parse_err, "error_type": "exec_error", "latency_ms": 0}
            else:
                res = await provider.call(name, args)

            step = Step(
                step=step_no,
                thought=(msg.content or "").strip(),
                tool=name,
                args=args,
                observation=res.get("content", ""),
                ok=bool(res.get("ok")),
                error_type=res.get("error_type"),
                latency_ms=int(res.get("latency_ms") or 0),
                tokens=usage,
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

    # 步数用尽：不给模型收尾的机会就白跑了。
    # 正确做法是再给它一次「只准说话、不准调工具」的机会，把已查到的整理成答案。
    traj.final_answer = _forced_summary(messages, step_no, max_steps)
    traj.total_ms = int((time.perf_counter() - started) * 1000)
    emit({"type": "final", "trajectory": traj.to_dict()})
    return traj


def _forced_summary(messages: list[dict], step_no: int, max_steps: int) -> str:
    """步数耗尽后的收尾调用：不带工具，只让它总结已有观察。"""
    closing = messages + [{
        "role": "user",
        "content": (
            f"（系统提示）工具调用次数已达上限（{step_no}/{max_steps}）。"
            "请只根据上面已经拿到的信息回答用户；拿不到的部分明确说拿不到，不要编造。"
            "不要再请求调用工具。"
        ),
    }]
    try:
        msg, _usage = llm_client.chat(closing, tools=None)
        text = (msg.content or "").strip()
        if text:
            return text
    except Exception as exc:  # noqa: BLE001 - 收尾失败也不该把整题作废
        return f"（已达到最大工具调用步数 {max_steps}，且收尾回答失败：{type(exc).__name__}）"
    return f"（已达到最大工具调用步数 {max_steps}，且未能生成回答。）"
