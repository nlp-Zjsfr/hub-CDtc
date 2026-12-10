"""
ReAct 主循环：Agent 的「引擎」。

职责只有一件事——把「问模型 → 解析动作 → 执行 → 回填观察 → 再问」这个循环跑完，
并保证它一定会停。

它不认识具体工具，只认 ToolProvider 协议的两个方法：
    openai_tools()              给模型看的工具清单
    call(tool_name, args)       执行一次调用，返回结构化结果

这样「工具怎么接入」的差异被压在 Provider 里，循环与展示层完全不用改。
"""

import json
import time
from datetime import datetime
from typing import Callable, Protocol

from common import llm_client
from common.trajectory import Step, Trajectory

SYSTEM_PROMPT = """你是一名智能客服助手，可以调用工具来帮助用户解决问题。

今天是 {today}（{weekday}）。用户说「昨天」「最近」这类相对时间时，先按上面的日期换算。

工作原则：
1. 涉及知识库内容（政策、流程、时效、费用）时，必须先用工具检索，不要凭记忆回答。
2. 检索到条目标题后，若需要具体答案，用 get_kb_entry 读取该条目正文再回答。
3. 用户想办一件事（投诉、报修、退款申请等）且知识库无法自助解决时，用 create_ticket 建单。
4. 工具返回失败时，如实说明「查不到」及原因，不要编造政策或时效。
5. 同一个调用连续失败两次就换参数或换工具，不要原样重试。
6. 回答尽量简洁：先给结论，再给依据（引用知识库条目），最后给下一步建议。

当前最多允许 {max_steps} 步工具调用，请用尽量少的步骤解决问题。"""


class ToolProvider(Protocol):
    """工具接入方的契约。循环只依赖这两个方法。"""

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
    不给任何工具的对照组。

    它的作用不是演示，而是给曲线一个起点：同一个模型、同一个问题，
    「不接工具」能拿多少分。没有这个数，「接上工具后涨了多少」就无从谈起。
    """

    name = "no_tools"

    def openai_tools(self) -> list[dict]:
        return []

    async def call(self, tool_name: str, args: dict) -> dict:
        return {"ok": False, "content": "当前没有可用工具", "error_type": "exec_error", "latency_ms": 0}


async def run_agent(
    question: str,
    provider: ToolProvider,
    *,
    max_steps: int = 8,
    emit: Emit | None = None,
) -> Trajectory:
    """跑一次完整的 Agent 问答；emit 让前端能「看着它一步步想」。"""
    emit = emit or _noop
    traj = Trajectory(question=question, mode=provider.name)
    started = time.perf_counter()

    now = datetime.now()
    weekdays = "一二三四五六日"

    messages: list[dict] = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT.format(
                max_steps=max_steps,
                today=now.strftime("%Y-%m-%d"),
                weekday="星期" + weekdays[now.weekday()],
            ),
        },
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

        # 一条 assistant 消息可能带多个工具调用：必须先整体回填一次，
        # 再逐条追加 tool 结果，否则下一次请求会 400。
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

            # 参数不是合法 JSON 本身就是一种「参数幻觉」，当失败处理并把错误喂回去。
            try:
                args = json.loads(raw_args)
                parse_err = ""
            except json.JSONDecodeError as e:
                args = {}
                parse_err = f"参数不是合法 JSON：{e}"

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

    # 步数用尽：再给模型一次「只准说话、不准调工具」的机会，把已查到的整理成答案，
    # 否则这一题等于白跑。
    traj.final_answer = _forced_summary(messages, step_no, max_steps)
    traj.total_ms = int((time.perf_counter() - started) * 1000)
    emit({"type": "final", "trajectory": traj.to_dict()})
    return traj


def _forced_summary(messages: list[dict], step_no: int, max_steps: int) -> str:
    """步数耗尽后的收尾调用：不带工具，只让它总结已有观察。"""
    closing = messages + [{
        "role": "user",
        "content": (
            f"（系统提示）工具调用次数已用完（{step_no}/{max_steps}）。"
            "请仅根据上面已经拿到的信息回答用户；拿不到的部分明确说拿不到，不要编造。"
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
