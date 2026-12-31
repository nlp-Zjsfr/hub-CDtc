"""
不调用真实大模型的管线自测。

把 common.llm_client.chat 换成一个**按消息内容路由的假模型**，就能不花钱地验证
「派发 subagent」这条链路：

  - agents 索引确实被拼进主 agent 的 system（谁可以被派发）
  - 主 agent 一轮里发起多个 dispatch_subagent（并行派发）
  - 子 agent 用**自己独立的窗口**跑：system 是它那份 .md、历史只有主 agent 给的 brief
  - 子 agent 的工具被限定在自己声明的范围内（最小权限）
  - 子 agent 只把**结论**回灌给主 agent，主 agent 据此收尾
  - 到了深度上限就派发不动了（防递归）

假模型是**无状态路由**（只看当前 messages 与 tools），所以多线程并发下结果依然确定。
"""

import asyncio
import json
import types
import unittest

from agents import registry as agent_registry
from agents.dispatch import DispatchProvider, ScopedProvider, dispatch_spec
from common import llm_client
from harness.context import ContextManager, Turn
from harness.react import run_agent
from tools.registry import ResearchToolProvider
from tools import data_source as ds

ROOT_INDEX_HINT = "可派发的 subagent"


class _TC:
    """假的 tool_call，形状与 openai SDK 返回的一致。"""

    def __init__(self, name, arguments="{}", id="call_1"):
        self.id = id
        self.function = types.SimpleNamespace(name=name, arguments=arguments)


class _Msg:
    def __init__(self, content="", tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls


_USAGE = {"prompt": 1, "completion": 1}


def _router(seen):
    """无状态假模型：按「可用工具里有没有 dispatch_subagent」区分主 / 子 agent。"""

    def fake_chat(messages, tools=None, temperature=0.0, timeout=None):
        names = {t["function"]["name"] for t in tools} if tools else set()
        seen.append({
            "system": messages[0]["content"],
            "tools": sorted(names),
            "messages": [dict(m) for m in messages],
        })
        has_tool_result = any(m.get("role") == "tool" for m in messages)

        # —— 主 agent：能派发
        if "dispatch_subagent" in names:
            if not has_tool_result:
                return _Msg("我分头安排。", tool_calls=[
                    _TC("dispatch_subagent",
                        json.dumps({"agent": "market-analyst",
                                    "brief": "调研海康威视近一年行情"}, ensure_ascii=False), id="d1"),
                    _TC("dispatch_subagent",
                        json.dumps({"agent": "news-analyst",
                                    "brief": "看海康威视最近的消息面"}, ensure_ascii=False), id="d2"),
                ]), _USAGE
            return _Msg("【综述】综合两位分析师：行情偏弱，消息面多空交织。"), _USAGE

        # —— 子 agent：各自先调一次自己的工具，再给结论
        if "search_news" in names:
            if not has_tool_result:
                return _Msg(tool_calls=[_TC("search_news",
                                            json.dumps({"keyword": "海康威视"}, ensure_ascii=False))]), _USAGE
            return _Msg("【消息面结论】多空交织，偏中性。"), _USAGE
        if "get_stock_quote" in names:
            if not has_tool_result:
                return _Msg(tool_calls=[_TC("get_stock_quote",
                                            json.dumps({"symbol": "002415"}, ensure_ascii=False))]), _USAGE
            return _Msg("【行情面结论】近一年区间下跌。"), _USAGE

        # 收尾（无工具）等兜底
        return _Msg("【收尾】依据已拿到的情况作答。"), _USAGE

    return fake_chat


class PipelineTest(unittest.TestCase):
    def setUp(self):
        self._real_chat = llm_client.chat

    def tearDown(self):
        llm_client.chat = self._real_chat      # 每个用例后还原，避免相互污染

    # ── 注册表层 ────────────────────────────────────────────────────────
    def test_agent_registry_index_and_load(self):
        names = [a["name"] for a in agent_registry.list_agents()]
        for expect in ("market-analyst", "fundamentals-analyst", "news-analyst", "risk-analyst"):
            self.assertIn(expect, names)

        index = agent_registry.index_block()
        self.assertIn("可派发的 subagent", index)
        self.assertIn("market-analyst", index)
        # 索引只放简介，正文不在里面
        self.assertNotIn("# 行情面分析师", index)

        m = agent_registry.load("market-analyst")
        self.assertEqual(m["tools"], ["get_stock_quote", "get_stock_kline"])
        self.assertEqual(m["max_steps"], 3)
        self.assertIn("行情面分析师", m["body"])

        self.assertIsNone(agent_registry.load("no-such-agent"))

    def test_dispatch_spec_enumerates_agents(self):
        spec = dispatch_spec()
        self.assertEqual(spec["function"]["name"], "dispatch_subagent")
        enum = spec["function"]["parameters"]["properties"]["agent"]["enum"]
        self.assertIn("news-analyst", enum)
        self.assertIn("risk-analyst", enum)

    # ── Provider / 权限 / 递归 ──────────────────────────────────────────
    def test_scoped_provider_filters_and_blocks(self):
        scoped = ScopedProvider(ResearchToolProvider(), ["search_news"])
        names = {t["function"]["name"] for t in scoped.openai_tools()}
        self.assertEqual(names, {"search_news"})       # 只剩允许的工具，且不含派发

        blocked = asyncio.run(scoped.call("get_fundamentals", {"symbol": "002415"}))
        self.assertFalse(blocked["ok"])

        allowed = asyncio.run(scoped.call("search_news", {"keyword": "海康威视"}))
        self.assertTrue(allowed["ok"])

    def test_depth_limit_removes_dispatch(self):
        prov = DispatchProvider(ResearchToolProvider(), max_depth=0)
        names = {t["function"]["name"] for t in prov.openai_tools()}
        self.assertNotIn("dispatch_subagent", names)

        res = asyncio.run(prov.call("dispatch_subagent", {"agent": "market-analyst", "brief": "x"}))
        self.assertFalse(res["ok"])

    def test_unknown_agent_returns_error(self):
        prov = DispatchProvider(ResearchToolProvider(), max_depth=1)
        res = asyncio.run(prov.call("dispatch_subagent", {"agent": "nope", "brief": "x"}))
        self.assertFalse(res["ok"])
        self.assertEqual(res["error_type"], "empty")

    # ── 端到端：主 agent 派发 + 汇总 ───────────────────────────────────
    def test_end_to_end_dispatch_and_synthesis(self):
        seen: list[dict] = []
        llm_client.chat = _router(seen)

        prov = DispatchProvider(ResearchToolProvider(), max_depth=1)
        traj = asyncio.run(run_agent(
            "评估海康威视", prov, max_steps=4,
            system_prompt="你是研究主管。",
            agents_index=agent_registry.index_block()))

        # 主 agent 的 system 里带了 agents 索引
        main_seen = [s for s in seen if "dispatch_subagent" in s["tools"]]
        self.assertTrue(main_seen)
        self.assertIn(ROOT_INDEX_HINT, main_seen[0]["system"])

        # 一次并行派发两个分析师
        dispatched = [r["agent"] for r in traj.subagents]
        self.assertEqual(set(dispatched), {"market-analyst", "news-analyst"})

        # 这轮 assistant 消息里带了 2 个 dispatch 调用（同一条消息 = 并行）
        dispatch_steps = [s for s in traj.steps if s.tool == "dispatch_subagent"]
        self.assertEqual(len(dispatch_steps), 2)
        for s in dispatch_steps:
            self.assertIsNotNone(s.sub)          # 子轨迹挂在了这一步上
            self.assertEqual(s.agent, s.args["agent"])

        # 子 agent 只用了自己声明的工具
        by_name = {r["agent"]: r for r in traj.subagents}
        self.assertEqual({s["tool"] for s in by_name["news-analyst"]["steps"]}, {"search_news"})
        self.assertEqual({s["tool"] for s in by_name["market-analyst"]["steps"]}, {"get_stock_quote"})

        # 主 agent 依据两份汇报收尾
        self.assertIn("综述", traj.final_answer)

    def test_subagent_context_is_isolated(self):
        seen: list[dict] = []
        llm_client.chat = _router(seen)

        prov = DispatchProvider(ResearchToolProvider(), max_depth=1)
        asyncio.run(run_agent(
            "评估海康威视", prov, max_steps=4,
            system_prompt="你是研究主管。",
            agents_index=agent_registry.index_block()))

        # 找子 agent 的第一次调用：工具里没有派发、但有它自己的工具
        sub_calls = [s for s in seen if "dispatch_subagent" not in s["tools"]
                     and s["tools"] and s["messages"][0]["content"].startswith("#")]
        self.assertTrue(sub_calls)

        market_body = agent_registry.load("market-analyst")["body"]
        market_calls = [s for s in sub_calls if s["system"].startswith(market_body.splitlines()[0])]
        self.assertTrue(market_calls)
        first = market_calls[0]

        # 子 agent 的 system 是它那份 .md，而不是主 agent 的 system
        self.assertNotIn("研究主管", first["system"])
        # 历史只有 [system, user(brief)]：主 agent 的历史一条都没进来
        self.assertEqual([m["role"] for m in first["messages"]], ["system", "user"])
        self.assertEqual(first["messages"][1]["content"], "调研海康威视近一年行情")

    # ── 工具层（离线数据）──────────────────────────────────────────────
    def test_offline_tools(self):
        prov = ResearchToolProvider()
        q = asyncio.run(prov.call("get_stock_quote", {"symbol": "海康威视"}))
        self.assertTrue(q["ok"])
        self.assertIn("002415", q["content"])

        k = asyncio.run(prov.call("get_stock_kline", {"symbol": "002415"}))
        self.assertTrue(k["ok"])

        f = asyncio.run(prov.call("get_fundamentals", {"symbol": "600519", "year": "2024"}))
        self.assertTrue(f["ok"])
        self.assertIn("1740.2", f["content"])

        n = asyncio.run(prov.call("search_news", {"keyword": "宁德时代"}))
        self.assertTrue(n["ok"])

        r = asyncio.run(prov.call("search_filings", {"query": "主要风险", "company": "002415"}))
        self.assertTrue(r["ok"])
        self.assertIn("第", r["content"])

        bad = asyncio.run(prov.call("get_stock_quote", {"symbol": "不存在的公司"}))
        self.assertFalse(bad["ok"])
        self.assertEqual(bad["error_type"], "empty")

    def test_symbol_alias_resolution(self):
        self.assertEqual(ds.resolve_symbol("海康"), "002415")
        self.assertEqual(ds.resolve_symbol("002415"), "002415")
        self.assertEqual(ds.resolve_symbol("sz300750"), "300750")
        self.assertIsNone(ds.resolve_symbol("腾讯"))

    # ── 上下文层 ────────────────────────────────────────────────────────
    def test_truncate_drops_old_but_keeps_user(self):
        cm = ContextManager(budget=200, reserve=0, threshold=0.5, strategy="truncate")
        history = [
            Turn("user", "评估海康"),
            Turn("assistant", "问题" * 200),
            Turn("user", "补充"),
            Turn("assistant", "追问" * 200),
        ]
        messages, ledger = cm.build(system="s", history=history)
        self.assertTrue(ledger.compacted)
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(sum(1 for m in messages if m["role"] == "user"), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
