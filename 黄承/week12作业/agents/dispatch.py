"""
在 harness 里派发 subagent。

这是本讲的核心，而它的实现只做了一件事：**把「派发」包成又一个 ToolProvider**。
主循环（harness/react.py）完全不知道 subagent 的存在——它只认 ToolProvider 的
`openai_tools()` 与 `call()`。所以「派发」不需要改循环，只是换了个 Provider。

三层结构：

    主 agent ──(dispatch_subagent 工具)──> DispatchProvider
                                              │  解析 brief、限定工具、装新窗口
                                              ▼
                                         ScopedProvider（只给该 subagent 允许的工具）
                                              │
                                              ▼
                                        run_agent(...)  ← 同一个循环，递归跑一遍

四个关键设计：

  1. **递归复用同一个循环**。子 agent 不是另写一套 agent，而是把 run_agent 再跑一遍，
     只是换了 system、换了一份**全新的 ContextManager**、换了受限的工具集。

  2. **上下文隔离**（本讲的卖点）。子 agent 的历史 = [它自己的 system] + [主 agent 给的 brief] +
     [它自己的工具往返]。主 agent 的历史一丁点都不流进去；反过来，子 agent 翻了多长的
     中间结果，也只把**最终结论**回灌给主 agent。于是「查了 8 页年报」这件事，
     在主 agent 的窗口里只占一行结论。

  3. **最小权限**。每个 subagent 的 .md 里写死了它能用的工具；ScopedProvider 据此过滤 schema，
     并在执行前再拦一道。行情分析师拿不到 `get_fundamentals`，就不会越界谈基本面。

  4. **深度限制**。默认只允许主 agent 派发一层（max_depth=1）：subagent 用的
     ScopedProvider 根本不暴露 dispatch_subagent，天然不会再往下派，防止无限递归。
"""

from __future__ import annotations

import time

from agents import registry as agent_registry
from harness.context import ContextManager
from harness.react import run_agent

# 派发工具的 schema 骨架；description 与 agent 枚举在运行时按注册表拼出来。
_DISPATCH_SPEC = {
    "type": "function",
    "function": {
        "name": "dispatch_subagent",
        "description": (
            "把一个**互不依赖**的调研子任务派给团队里的专业分析师（见系统提示里的索引）。"
            "分析师会拿着你写的 brief 自己查数据、自己得结论，只把结论回给你——"
            "它的中间过程不会占用你的上下文。"
            "\n用法：要并行调研多个面（基本面 / 消息面 / 行情面 / 风险）时，"
            "在**同一条消息里发起多个 dispatch_subagent**，它们会并发执行。"
            "\nbrief 要写清楚：查谁、什么时间范围、要回答的具体问题、要什么形式的结论。"
            "\n不要用于：你自己一步就能查到的简单取数 → 直接用取数工具。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "agent": {"type": "string", "description": "要派发的分析师名字，照抄索引里的那个。"},
                "brief": {"type": "string", "description": "给这个分析师的委托说明：查谁、查什么、要什么结论。"},
            },
            "required": ["agent", "brief"],
        },
    },
}


def dispatch_spec(reg=agent_registry) -> dict:
    """按注册表把 agent 名字做成 enum，并附上每个 agent 的「何时派」。"""
    spec = {
        "type": "function",
        "function": {
            "name": "dispatch_subagent",
            "description": _DISPATCH_SPEC["function"]["description"],
            "parameters": {
                "type": "object",
                "properties": dict(_DISPATCH_SPEC["function"]["parameters"]["properties"]),
                "required": ["agent", "brief"],
            },
        },
    }
    names = [a["name"] for a in reg.list_agents()]
    if names:
        spec["function"]["parameters"]["properties"]["agent"]["enum"] = names
        roster = "；".join(f"{a['name']}（{a['when_to_use'] or a['description']}）" for a in reg.list_agents())
        spec["function"]["description"] += f"\n可派发的分析师：{roster}。"
    return spec


class ScopedProvider:
    """把基础 Provider 的工具限定到一个子集，且**不暴露任何派发能力**。

    这是「最小权限」与「防递归」的同一处落点：subagent 看到的工具就这么多，
    想越权调别的工具、或想再往下派一个 subagent，都从这里被挡住。
    """

    def __init__(self, base, allow: list[str]):
        self.base = base
        self.allow = set(allow)
        self.name = f"{base.name}:scoped"

    def openai_tools(self) -> list[dict]:
        return [t for t in self.base.openai_tools() if t["function"]["name"] in self.allow]

    async def call(self, tool_name: str, args: dict) -> dict:
        if tool_name not in self.allow:
            return {"ok": False, "content": f"当前 subagent 不允许调用工具 {tool_name}",
                    "error_type": "exec_error", "latency_ms": 0}
        return await self.base.call(tool_name, args)


def make_child_emit(parent_emit, name: str, depth: int):
    """给子 agent 的 emit 包一层：标上是谁、在第几层，便于演示时看清嵌套。"""
    def emit(event: dict) -> None:
        ev = dict(event)
        ev["agent"] = name
        ev["depth"] = depth
        parent_emit(ev)
    return emit


class DispatchProvider:
    """把「派发 subagent」接到基础工具层之上。实现 ToolProvider 契约。

    参数：
      base       基础工具层（如 ResearchToolProvider）——subagent 用它取数
      registry   subagent 注册表
      emit       父级事件回调（子 agent 的事件会带上 agent 名转发出去）
      depth      当前深度；主 agent 为 0。depth >= max_depth 时不再暴露 dispatch
      max_depth  最多允许派发几层，默认 1（只有主 agent 能派发）
      sub_budget 每个 subagent 独立上下文窗口的预算
    """

    name = "research_team"

    def __init__(self, base, registry=None, *, emit=None, depth: int = 0,
                 max_depth: int = 1, sub_budget: int = 32_000):
        self.base = base
        self.registry = registry or agent_registry
        self.emit = emit or (lambda _e: None)
        self.depth = depth
        self.max_depth = max_depth
        self.sub_budget = sub_budget
        # 记录本次运行派发过哪些 subagent（子轨迹的原样记录，供存档与回放）。
        self.subagents: list[dict] = []

    @property
    def can_dispatch(self) -> bool:
        return self.depth < self.max_depth

    def openai_tools(self) -> list[dict]:
        tools = list(self.base.openai_tools())
        if self.can_dispatch:
            tools.append(dispatch_spec(self.registry))
        return tools

    async def call(self, tool_name: str, args: dict) -> dict:
        if tool_name == "dispatch_subagent":
            if not self.can_dispatch:
                return {"ok": False, "content": "当前层级不允许再派发 subagent（已达最大深度）。",
                        "error_type": "exec_error", "latency_ms": 0}
            return await self._dispatch(args or {})
        return await self.base.call(tool_name, args)

    async def _dispatch(self, args: dict) -> dict:
        started = time.perf_counter()

        def done(ok: bool, content: str, error_type: str | None = None, **extra) -> dict:
            return {"ok": ok, "content": content, "error_type": error_type,
                    "latency_ms": int((time.perf_counter() - started) * 1000), **extra}

        name = str(args.get("agent", "")).strip()
        brief = str(args.get("brief", "")).strip()

        defn = self.registry.load(name)
        if defn is None:
            return done(False, f"没有名为 {name!r} 的分析师。可派发：{self.registry.available_names()}。", "empty")
        if not brief:
            return done(False, f"派发给 {name} 的 brief 不能为空。", "exec_error")

        # 子 agent 用的工具被限定在 defn['tools'] 内，且不含派发。
        scoped = ScopedProvider(self.base, defn["tools"])
        child_emit = make_child_emit(self.emit, name, self.depth + 1)

        self.emit({"type": "subagent_start", "agent": name, "brief": brief,
                   "tools": list(defn["tools"]), "max_steps": defn["max_steps"]})

        try:
            sub_traj = await run_agent(
                brief, scoped,
                system_prompt=defn["body"],
                max_steps=defn["max_steps"],
                context=ContextManager(budget=self.sub_budget),   # 全新窗口 = 上下文隔离
                emit=child_emit,
            )
        except Exception as e:                       # 子 agent 崩了不该带崩主 agent
            return done(False, f"分析师 {name} 执行失败：{type(e).__name__}: {e}", "exec_error", agent=name)

        summary = (sub_traj.final_answer or "").strip()
        record = {
            "agent": name,
            "brief": brief,
            "summary": summary,
            "tools": list(defn["tools"]),
            "steps": [s.to_dict() for s in sub_traj.steps],
            "tokens": sub_traj.total_tokens,
            "ms": sub_traj.total_ms,
        }
        self.subagents.append(record)
        self.emit({"type": "subagent_end", "agent": name, "summary": summary, "ms": sub_traj.total_ms})

        # 回灌给主 agent 的只有一段结论；子 agent 翻过的中间结果不进来。
        content = f"【{name} 的汇报】\n{summary or '（未产出结论）'}"
        return done(True, content, None, agent=name, sub=record)
