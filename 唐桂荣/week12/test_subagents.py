"""离线验证派发、上下文隔离和超时回退。python -m unittest harness.test_subagents"""

import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from common import llm_client
from harness.context import Turn
from harness.react import run_agent
from modes.function_call.runner import FunctionCallProvider, make_subagent_manager
from tools import registry


def reply(content="", *calls):
    tool_calls = [
        SimpleNamespace(id=call_id,
                        function=SimpleNamespace(name=name, arguments=arguments))
        for call_id, name, arguments in calls
    ]
    return SimpleNamespace(content=content, tool_calls=tool_calls), {"prompt": 10, "completion": 2}


class SubagentTests(unittest.IsolatedAsyncioTestCase):
    async def test_isolated_read_only_child_returns_one_tool_message(self):
        requests = []
        events = []
        script = iter([
            reply("", ("parent-call", "delegate_task", '{"task":"查年报","context":"金额用万元"}')),
            reply("", ("forbidden", "memory_write", "{}"),
                  ("nested", "delegate_task", '{"task":"试着嵌套"}'),
                  ("lookup", "search_report", '{"query":"主营收入"}')),
            reply("结论和来源：太极股份 2024 年报第 12 页"),
            reply("主代理最终答复"),
        ])

        def chat(messages, tools=None, **kwargs):
            requests.append((messages, tools))
            return next(script)

        manager = make_subagent_manager(prepare=lambda _: ("子任务记忆", "子任务技能"))
        with patch.object(llm_client, "chat", side_effect=chat), patch.object(
            registry, "dispatch", return_value={"ok": True, "content": "年报原文"}
        ) as dispatch:
            result = await run_agent(
                "当前用户问题", FunctionCallProvider(), subagents=manager, emit=events.append,
                history=[Turn("user", "父历史内容")], memory_block="父代理记忆",
            )

        dispatch.assert_called_once_with("search_report", {"query": "主营收入"})
        self.assertEqual(result.final_answer, "主代理最终答复")
        self.assertEqual([event["type"] for event in events].count("final"), 1)
        child_messages, child_tools = requests[1]
        self.assertEqual([m["role"] for m in child_messages], ["system", "user"])
        self.assertIn("子任务记忆", child_messages[0]["content"])
        self.assertIn("子任务技能", child_messages[0]["content"])
        self.assertNotIn("父代理记忆", child_messages[0]["content"])
        self.assertIn("金额用万元", child_messages[1]["content"])
        self.assertEqual({t["function"]["name"] for t in child_tools},
                         {"search_report", "query_graph", "read_report_section"})
        child_call_results = [m for m in requests[2][0] if m["role"] == "tool"]
        self.assertEqual([m["tool_call_id"] for m in child_call_results],
                         ["forbidden", "nested", "lookup"])
        main_call_results = [m for m in requests[-1][0] if m["role"] == "tool"]
        self.assertEqual(len(main_call_results), 1)
        self.assertEqual(main_call_results[0]["tool_call_id"], "parent-call")
        self.assertIn("第 12 页", main_call_results[0]["content"])
        self.assertEqual(result.run_tokens, {"prompt": 20, "completion": 4})
        self.assertEqual(result.subagent_tokens, {"prompt": 20, "completion": 4})
        self.assertEqual(result.total_tokens, {"prompt": 10, "completion": 2})
        child, = result.subagents
        self.assertEqual(child.parent_agent_id, result.agent_id)
        self.assertEqual(child.status, "completed")
        self.assertEqual(result.to_dict()["subagents"][0]["trajectory"]["step_count"], 3)

    async def test_timeout_returns_control_and_enforces_dispatch_limit(self):
        started = threading.Event()
        release = threading.Event()
        dispatch_calls = 0

        def chat(messages, tools=None, **kwargs):
            nonlocal dispatch_calls
            if "timeout" in kwargs:
                started.set()
                release.wait(3)
                return reply("超时后的结果")
            if messages[-1]["role"] == "user":
                dispatch_calls += 1
                return reply("", ("a", "delegate_task", '{"task":"查甲"}'),
                             ("b", "delegate_task", '{"task":"查乙"}'))
            self.assertIn("子代理超时", messages[-2]["content"])
            self.assertIn("上限", messages[-1]["content"])
            return reply("根据现有证据回答")

        try:
            with patch.object(llm_client, "chat", side_effect=chat):
                result = await run_agent("查两家", FunctionCallProvider(),
                                         subagents=make_subagent_manager(timeout=0.2, max_subagents=1))
            self.assertTrue(started.is_set())
            self.assertEqual(dispatch_calls, 1)
            self.assertEqual(result.final_answer, "根据现有证据回答")
            self.assertEqual([step.error_type for step in result.steps], ["timeout", "exec_error"])
            self.assertEqual([child.status for child in result.subagents], ["timeout"])
        finally:
            release.set()

    async def test_tool_budget_preserves_all_call_ids_on_forced_summary(self):
        requests = []
        script = iter([
            reply("", ("first", "delegate_task", '{"task":"甲"}'),
                  ("second", "delegate_task", '{"task":"乙"}')),
            reply("子代理结果"),
            reply("主代理收尾"),
        ])

        def chat(messages, tools=None, **kwargs):
            requests.append((messages, tools))
            return next(script)

        with patch.object(llm_client, "chat", side_effect=chat):
            result = await run_agent("查两家", FunctionCallProvider(), max_steps=1,
                                     subagents=make_subagent_manager())
        self.assertEqual(result.step_count, 1)
        self.assertEqual(len(result.subagents), 1)
        messages, tools = requests[-1]
        self.assertIsNone(tools)
        self.assertEqual([m["tool_call_id"] for m in messages if m["role"] == "tool"], ["first", "second"])
        self.assertEqual(result.run_tokens, {"prompt": 20, "completion": 4})
