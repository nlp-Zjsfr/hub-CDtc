"""
ReAct 主循环。

Function Call 接入方式用这一个循环，差别只在 ToolProvider：
  - 循环负责「问模型 → 解析动作 → 执行 → 回填观察 → 再问」；
  - Provider 负责「工具怎么暴露给模型」和「一次调用怎么执行」。

**Agent 的循环逻辑与工具的接入方式无关**：
换 Provider，同一段循环代码就能驱动不同的工具暴露/调用方式。

Subagent：
  - 只有顶层 Agent 的工具清单和系统提示里会出现 spawn_subagent；
  - 一次顶层问答最多派发 3 个子 Agent，配额在整次问答内共享；
  - 子 Agent 复用同一个 ReAct 循环，但 allow_subagents=False：既看不到也无法调用 spawn_subagent；
  - 子 Agent 拥有独立消息上下文，只把最终回答作为父 Agent 的工具观察回填。
"""

import json
import time
from dataclasses import dataclass
from typing import Any, Callable, Protocol

from common import llm_client
from common.trajectory import Step, Trajectory

MAX_SUBAGENTS = 3
SUBAGENT_MAX_STEPS = 6
SUBAGENT_TOOL_NAME = "spawn_subagent"

_BASE_SYSTEM_PROMPT = """{role_header}

- search_report：检索本课的年报语料（5 家公司 2023–2025 年年报），用于单点事实——
  某个数字、某个指标、某句表述。
- query_graph：查询控股关系与关联交易图，用于多跳、聚合、时序、以及「有没有」的否证问题。
- web_search：搜索互联网上的实时/外部信息（最新新闻、公告、政策、市场动态、公司近况等），
  返回带 URL 与发布日期的网页结果。{subagent_tool_line}

今天是 {today}（{weekday}）。用户说「最近」「上个月」「今年」这类相对时间时，
必须先按上面的日期换算成具体日期，再传给工具——你无法从训练数据里知道今天是几号。

工作原则：
1. 涉及年报里的数字、指标或原文时，必须用 search_report 获取，绝不凭记忆或推测回答；
   股权/关联关系类问题用 query_graph；年报覆盖不到的实时或外部信息用 web_search。
2. 工具返回失败或为空时，如实告诉用户「查不到」以及原因，不要编造一个看起来合理的答案。
3. 需要多个信息才能回答时，分步调用工具，每一步只做一件事。
4. 同一个调用连续失败两次就停下来，换参数或换工具，不要原样重试。
5. 引用来源：引用年报时写明「公司 年份 第N页」；引用网页时写明标题、URL 与发布日期。
   任何数据都要说明来源与时间点（网页是实时的，会变）。
6. 不做投资建议、不预测涨跌；用户问到时直接说明这超出你的能力边界。{delegation_rule}

当前最多允许 {max_steps} 步工具调用，请优先用最少步骤解决问题。"""

_MAIN_ROLE_HEADER = "你是一名投研分析助手，可以使用以下工具查询真实数据："
_SUBAGENT_ROLE_HEADER = (
    "你是主 Agent 派发的一个子 Agent，负责独立完成一项子任务，最后把结果交还给主 Agent。\n"
    "你只能使用以下三个查询工具，不能再派发子 Agent："
)

_SUBAGENT_TOOL_LINE = (
    "\n- spawn_subagent：把一项独立的子任务派发给子 Agent，返回子 Agent 的最终回答。"
    f"一次问答最多可派发 {MAX_SUBAGENTS} 个子 Agent，子 Agent 不能再派发子 Agent。"
    "\n  只在问题能拆成多个互不依赖的子任务（如同时对比多家公司、多个年份/口径）时使用；"
    "一步就能查到的单点事实直接自己调工具。子 Agent 看不到你的对话上下文，"
    "task 里要写清问题、范围与期望返回的内容。收到子 Agent 的回答后由你核对并汇总作答。"
)

_DELEGATION_RULE = (
    "\n7. 收到子 Agent 的回答后要核对来源与口径；最终答复仍由你统一给出，"
    "不要让子 Agent 代替你直接回复用户。"
)

SUBAGENT_TOOL_SPEC: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": SUBAGENT_TOOL_NAME,
        "description": (
            f"把一项独立的子任务派发给子 Agent（一次问答最多 {MAX_SUBAGENTS} 个）。"
            "子 Agent 拥有独立的对话上下文，可使用 search_report / query_graph / web_search 三个工具，"
            "只把最终回答返回给你；子 Agent 不能再派发子 Agent。"
            "\n适用：需要分别调研多家公司、多个年份或多个独立子问题，再由你汇总的任务。"
            "\n不适用：一步就能查到的单点事实、必须依赖你当前上下文才能做的步骤——直接调用相应工具。"
            "\ntask 要写清：子任务的问题、范围（公司/年份等）与期望返回的内容。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "给子 Agent 的完整任务说明（它看不到父 Agent 的对话历史）。",
                },
            },
            "required": ["task"],
        },
    },
}


def _system_prompt(*, max_steps: int, allow_subagents: bool,
                   today: str, weekday: str) -> str:
    """主 Agent 与子 Agent 共用同一套查询规则，只有角色说明与派发说明不同。"""
    return _BASE_SYSTEM_PROMPT.format(
        role_header=_MAIN_ROLE_HEADER if allow_subagents else _SUBAGENT_ROLE_HEADER,
        subagent_tool_line=_SUBAGENT_TOOL_LINE if allow_subagents else "",
        delegation_rule=_DELEGATION_RULE if allow_subagents else "",
        max_steps=max_steps,
        today=today,
        weekday=weekday,
    )


class ToolProvider(Protocol):
    """工具接入方的契约。各接入方式自行实现，循环只认这两个方法。"""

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

    它的作用不是演示，而是给曲线一个起点：
    「同一个模型、同一个问题，不接工具能拿多少分」。
    没有这个数，「接上工具后涨了多少」就无从谈起。
    """

    name = "no_tools"

    def openai_tools(self) -> list[dict]:
        return []

    async def call(self, tool_name: str, args: dict) -> dict:
        return {"ok": False, "content": "当前没有可用工具", "error_type": "exec_error", "latency_ms": 0}


@dataclass
class SubagentBudget:
    """一次顶层 run_agent 内共享的子 Agent 配额（顺序执行，无需加锁）。"""

    limit: int = MAX_SUBAGENTS
    used: int = 0

    @property
    def remaining(self) -> int:
        return max(0, self.limit - self.used)

    def acquire(self) -> int | None:
        """占用一个名额并返回编号（1 起）；配额用完返回 None。"""
        if self.used >= self.limit:
            return None
        self.used += 1
        return self.used


async def _spawn_subagent(
    args: dict,
    provider: ToolProvider,
    *,
    budget: SubagentBudget,
    emit: Emit,
    parent_traj: Trajectory,
    parent_max_steps: int,
) -> dict:
    """
    spawn_subagent 的真正执行入口。

    子 Agent 是一次独立的 run_agent：独立消息、独立步数预算、独立轨迹；
    它拿不到 spawn_subagent 的 schema，执行层也会用 allow_subagents=False 再兜一层。
    子 Agent 失败时按一次失败的工具调用返回给父 Agent，而不是打断父循环。
    """
    started = time.perf_counter()
    if not isinstance(args, dict):
        return {"ok": False, "content": "spawn_subagent 的参数必须是 JSON 对象。",
                "error_type": "bad_args", "latency_ms": 0, "data": None}
    task = str(args.get("task") or "").strip()
    if not task:
        return {"ok": False, "content": "task 不能为空：请写清要交给子 Agent 的完整任务。",
                "error_type": "bad_args", "latency_ms": 0, "data": None}

    sub_id = budget.acquire()
    if sub_id is None:
        return {
            "ok": False,
            "content": (f"子 Agent 数量已达上限（最多 {budget.limit} 个），不能再派发。"
                        "请根据已经拿到的结果继续完成任务。"),
            "error_type": "exec_error",
            "latency_ms": 0,
            "data": None,
        }

    # 子 Agent 的步数不超过父 Agent 配置，也不超过固定上限。
    sub_max_steps = min(SUBAGENT_MAX_STEPS, max(1, parent_max_steps))
    emit({"type": "subagent_start", "subagent": sub_id, "task": task,
          "max_steps": sub_max_steps, "remaining": budget.remaining})

    def sub_emit(event: dict) -> None:
        # 不透传子 Agent 的 start/final：开始与结束由外层统一发，
        # 其余过程事件加 subagent 编号，避免与主 Agent 的 step 编号混淆。
        etype = event.get("type")
        if etype == "tool_start":
            emit({"type": "subagent_tool_start", "subagent": sub_id,
                  "step": event.get("step"), "tool": event.get("tool"),
                  "args": event.get("args") or {}, "raw_args": event.get("raw_args", "")})
        elif etype == "step":
            emit({"type": "subagent_step", "subagent": sub_id, "step": event.get("step")})

    try:
        sub_traj = await run_agent(
            task,
            provider,
            max_steps=sub_max_steps,
            emit=sub_emit,
            allow_subagents=False,
        )
        answer = (sub_traj.final_answer or "").strip()
        ok = bool(answer)
        error_type = None if ok else "empty"
        content = answer or "子 Agent 未返回回答。"
    except Exception as e:  # 子 Agent 失败不能打断父循环，按工具失败回填
        ok = False
        error_type = "exec_error"
        content = f"子 Agent 执行失败：{type(e).__name__}: {e}"
        answer = ""
        sub_traj = None

    latency_ms = int((time.perf_counter() - started) * 1000)
    record = {
        "id": sub_id,
        "task": task,
        "answer": answer,
        "ok": ok,
        "error_type": error_type,
        "latency_ms": latency_ms,
        "trajectory": sub_traj.to_dict() if sub_traj is not None else None,
    }
    parent_traj.subagents.append(record)
    emit({"type": "subagent_end", "subagent": sub_id, "ok": ok,
          "answer": answer, "error_type": error_type, "latency_ms": latency_ms,
          "error": None if ok else content, "trajectory": record["trajectory"]})
    return {"ok": ok, "content": content, "error_type": error_type,
            "latency_ms": latency_ms,
            "data": {"subagent": sub_id, "task": task,
                     "error": None if ok else content}}


async def run_agent(
    question: str,
    provider: ToolProvider,
    *,
    max_steps: int = 8,
    emit: Emit | None = None,
    allow_subagents: bool = True,
) -> Trajectory:
    """
    跑一次完整的 Agent 问答。

    emit 是给前端的回调：每完成一步就推一次事件，而不是等整个轨迹跑完才一次性返回。
    现场演示时「看着它一步步想」和「最后蹦出一个 JSON」是完全不同的观感。

    allow_subagents=False 用于子 Agent：工具清单里不加 spawn_subagent，
    且在循环里显式拒绝模型幻觉出的 spawn_subagent 调用（双保险）。
    """
    emit = emit or _noop
    traj = Trajectory(question=question, mode=provider.name)
    started = time.perf_counter()
    base_tools = list(provider.openai_tools())
    # 连基础工具都没有的 Provider（如 NoToolProvider）是纯基线，不能凭空获得 subagent 能力。
    if not base_tools:
        allow_subagents = False
    budget = SubagentBudget() if allow_subagents else None

    from datetime import datetime
    now = datetime.now()
    weekdays = "一二三四五六日"

    messages: list[dict] = [
        {"role": "system", "content": _system_prompt(
            max_steps=max_steps,
            allow_subagents=allow_subagents,
            today=now.strftime("%Y-%m-%d"),
            weekday="星期" + weekdays[now.weekday()],
        )},
        {"role": "user", "content": question},
    ]
    tools = base_tools
    if allow_subagents:
        tools.append(SUBAGENT_TOOL_SPEC)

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

        # 一条 assistant 消息里可能带多个工具调用，必须先把它整体回填一次，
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

            # 参数解析失败本身就是一种「参数幻觉」：模型偶尔会输出不合法 JSON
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
            elif name == SUBAGENT_TOOL_NAME:
                if budget is None:
                    # 子 Agent 即使幻觉出这个工具名，也不能继续派发子 Agent
                    res = {"ok": False,
                           "content": "子 Agent 不能再派发子 Agent：当前会话不允许使用 spawn_subagent。",
                           "error_type": "exec_error", "latency_ms": 0, "data": None}
                else:
                    res = await _spawn_subagent(
                        args, provider, budget=budget, emit=emit,
                        parent_traj=traj, parent_max_steps=max_steps,
                    )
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
    # 实测（compare 两家公司那种题）模型会把步数全花在查数据上，然后被直接掐断，
    # 输出一句「已达到最大步数」，等于这一题完全作废。
    # 正确做法是再给它一次「只准说话、不准调工具」的机会，把已经查到的整理成答案。
    traj.final_answer = _forced_summary(messages, provider, step_no, max_steps)
    traj.total_ms = int((time.perf_counter() - started) * 1000)
    emit({"type": "final", "trajectory": traj.to_dict()})
    return traj


def _forced_summary(messages: list[dict], provider, step_no: int, max_steps: int) -> str:
    """步数耗尽后的收尾调用：不带工具，只让它总结已有观察。"""
    closing = messages + [{
        "role": "user",
        "content": (
            f"（系统提示）工具调用次数已用完（{step_no}/{max_steps}）。"
            "请仅根据上面已经拿到的信息回答用户；"
            "拿不到的部分明确说拿不到，不要编造。不要再请求调用工具。"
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
