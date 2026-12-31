"""
Subagent 功能的纯逻辑测试（不调用真实 LLM / 检索 / 图谱 / 网络）。

运行：
  python -m unittest discover -s tests -v
"""

import asyncio
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from harness import react  # noqa: E402
from modes.function_call.runner import FunctionCallProvider, run  # noqa: E402


def msg(content="", tool_calls=None):
    return SimpleNamespace(content=content, tool_calls=tool_calls or None)


def tc(call_id, name, args):
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=json.dumps(args, ensure_ascii=False)),
    )


class ScriptedLLM:
    """按「工具清单里有没有 spawn_subagent」区分主 Agent 与子 Agent，并按脚本返回消息。"""

    def __init__(self):
        self.main_calls = []
        self.sub_calls = []
        self.main_script = []
        self.sub_script = []

    def __call__(self, messages, tools=None, temperature=0.0):
        tool_names = [(t.get("function") or {}).get("name") for t in (tools or [])]
        is_main = "spawn_subagent" in tool_names
        record = {"messages": [dict(m) for m in messages], "tool_names": tool_names}
        if is_main:
            self.main_calls.append(record)
            reply = self.main_script.pop(0)
        else:
            self.sub_calls.append(record)
            reply = self.sub_script.pop(0)
        if callable(reply):
            reply = reply(messages, tools)
        return reply, {"prompt": 1, "completion": 1}


class FakeProvider:
    """只实现一个查询工具的 Provider，用来验证子 Agent 确实能调用基础工具。"""

    name = "fake"

    def __init__(self):
        self.calls = []

    def openai_tools(self):
        return [{
            "type": "function",
            "function": {
                "name": "search_report",
                "description": "检索",
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
        }]

    async def call(self, tool_name, args):
        self.calls.append((tool_name, args))
        return {"ok": True, "content": "片段结果（某公司 2024 第3页）",
                "error_type": None, "latency_ms": 3, "data": None}


class SubagentTests(unittest.TestCase):
    def test_main_can_spawn_subagent_with_isolated_context(self):
        llm = ScriptedLLM()
        llm.main_script = [
            msg(tool_calls=[tc("call_1", "spawn_subagent",
                               {"task": "查萤石网络2024年营业收入，给出处"})]),
            msg(content="萤石网络2024年营业收入见子 Agent 查到的结果。"),
        ]
        llm.sub_script = [
            msg(content="萤石网络 2024 年营业收入为 XXX（萤石网络 2024 第10页）。"),
        ]
        events = []

        with patch.object(react.llm_client, "chat", llm):
            traj = asyncio.run(react.run_agent(
                "萤石网络2024年营业收入是多少？", FunctionCallProvider(),
                max_steps=8, emit=events.append,
            ))

        # 主 Agent 的工具清单有 spawn_subagent；子 Agent 没有
        self.assertEqual(len(llm.main_calls), 2)
        self.assertEqual(len(llm.sub_calls), 1)
        self.assertIn("spawn_subagent", llm.main_calls[0]["tool_names"])
        self.assertNotIn("spawn_subagent", llm.sub_calls[0]["tool_names"])
        self.assertEqual(
            sorted(llm.main_calls[0]["tool_names"]),
            sorted(["search_report", "query_graph", "web_search", "spawn_subagent"]),
        )
        # 子 Agent 有独立上下文：只有 system + 任务本身这一条 user 消息
        self.assertEqual([m["role"] for m in llm.sub_calls[0]["messages"]],
                         ["system", "user"])
        self.assertEqual(llm.sub_calls[0]["messages"][1]["content"],
                         "查萤石网络2024年营业收入，给出处")
        self.assertIn("不能再派发子 Agent", llm.sub_calls[0]["messages"][0]["content"])
        # 子 Agent 的最终回答作为父 Agent 的工具结果回填
        main_msgs = llm.main_calls[1]["messages"]
        tool_msgs = [m for m in main_msgs if m.get("role") == "tool"]
        self.assertEqual(len(tool_msgs), 1)
        self.assertEqual(tool_msgs[0]["tool_call_id"], "call_1")
        self.assertIn("萤石网络 2024 年营业收入为", tool_msgs[0]["content"])

        # 父轨迹：一步 spawn 调用 + 子 Agent 的完整轨迹
        self.assertEqual(traj.step_count, 1)
        self.assertEqual(traj.steps[0].tool, "spawn_subagent")
        self.assertTrue(traj.steps[0].ok)
        self.assertEqual(len(traj.subagents), 1)
        sub = traj.subagents[0]
        self.assertEqual(sub["id"], 1)
        self.assertEqual(sub["task"], "查萤石网络2024年营业收入，给出处")
        self.assertTrue(sub["ok"])
        self.assertEqual(sub["trajectory"]["final_answer"], sub["answer"])
        self.assertEqual(sub["trajectory"]["subagent_count"], 0)
        d = traj.to_dict()
        self.assertEqual(d["subagent_count"], 1)
        self.assertEqual(len(d["subagents"]), 1)
        self.assertEqual(traj.final_answer, "萤石网络2024年营业收入见子 Agent 查到的结果。")

        types = [e["type"] for e in events]
        self.assertIn("subagent_start", types)
        self.assertIn("subagent_end", types)
        start = next(e for e in events if e["type"] == "subagent_start")
        end = next(e for e in events if e["type"] == "subagent_end")
        self.assertEqual(start["remaining"], 2)
        self.assertEqual(end["subagent"], 1)
        self.assertTrue(end["ok"])

    def test_at_most_three_subagents_per_run(self):
        llm = ScriptedLLM()
        calls = [tc(f"call_{i}", "spawn_subagent", {"task": f"子任务{i}"})
                 for i in range(1, 5)]
        llm.main_script = [msg(tool_calls=calls), msg(content="汇总完成")]
        llm.sub_script = [msg(content=f"子结果{i}") for i in range(1, 4)]
        events = []

        with patch.object(react.llm_client, "chat", llm):
            traj = asyncio.run(react.run_agent(
                "同时派发四个子任务", FunctionCallProvider(),
                max_steps=8, emit=events.append,
            ))

        self.assertEqual(len(traj.subagents), 3)
        self.assertEqual(len(llm.sub_calls), 3)
        self.assertEqual(traj.step_count, 4)
        self.assertTrue(all(s.ok for s in traj.steps[:3]))
        self.assertFalse(traj.steps[3].ok)
        self.assertIn("上限", traj.steps[3].observation)
        self.assertEqual(traj.to_dict()["subagent_count"], 3)
        self.assertEqual(traj.final_answer, "汇总完成")
        # 第 4 次尝试没有触发新的子 Agent，也没有产生 subagent_start
        starts = [e for e in events if e["type"] == "subagent_start"]
        self.assertEqual(len(starts), 3)
        self.assertEqual([s["remaining"] for s in starts], [2, 1, 0])

    def test_subagent_cannot_spawn_even_if_it_tries(self):
        llm = ScriptedLLM()
        llm.main_script = [
            msg(tool_calls=[tc("call_1", "spawn_subagent", {"task": "只查一个数"})]),
            msg(content="父 Agent 最终答复"),
        ]

        def sub_first(_messages, _tools):
            # 子 Agent 被诱导幻觉出不在工具清单里的 spawn_subagent
            return msg(tool_calls=[tc("sub_call_1", "spawn_subagent",
                                      {"task": "再派一个子 Agent"})])

        llm.sub_script = [sub_first, msg(content="子 Agent 最终答复")]

        with patch.object(react.llm_client, "chat", llm):
            traj = asyncio.run(react.run_agent(
                "测试子 Agent 递归", FunctionCallProvider(),
                max_steps=8, emit=lambda _e: None,
            ))

        # 只有 1 个子 Agent，幻觉出的第二次派发被拒绝，没有新子 Agent 被执行
        self.assertEqual(len(traj.subagents), 1)
        self.assertEqual(len(llm.sub_calls), 2)
        self.assertNotIn("spawn_subagent", llm.sub_calls[0]["tool_names"])
        sub_traj = traj.subagents[0]["trajectory"]
        self.assertEqual(sub_traj["step_count"], 1)
        self.assertEqual(sub_traj["steps"][0]["tool"], "spawn_subagent")
        self.assertFalse(sub_traj["steps"][0]["ok"])
        self.assertEqual(sub_traj["steps"][0]["error_type"], "exec_error")
        self.assertIn("不能再派发", sub_traj["steps"][0]["observation"])
        self.assertEqual(sub_traj["subagent_count"], 0)
        # 拒绝信息回填后子 Agent 仍能继续收尾
        sub_msgs = llm.sub_calls[1]["messages"]
        tool_msgs = [m for m in sub_msgs if m.get("role") == "tool"]
        self.assertEqual(len(tool_msgs), 1)
        self.assertIn("不能再派发", tool_msgs[0]["content"])
        self.assertEqual(traj.subagents[0]["answer"], "子 Agent 最终答复")
        self.assertEqual(traj.final_answer, "父 Agent 最终答复")

    def test_subagent_failure_becomes_tool_error(self):
        llm = ScriptedLLM()
        llm.main_script = [
            msg(tool_calls=[tc("call_1", "spawn_subagent", {"task": "会失败的任务"})]),
            msg(content="子 Agent 失败后父 Agent 仍能收尾"),
        ]

        def failing_sub(_messages, _tools):
            raise RuntimeError("模拟子 Agent 网络错误")

        llm.sub_script = [failing_sub]

        with patch.object(react.llm_client, "chat", llm):
            traj = asyncio.run(react.run_agent(
                "测试子 Agent 失败", FunctionCallProvider(),
                max_steps=8, emit=lambda _e: None,
            ))

        self.assertEqual(traj.final_answer, "子 Agent 失败后父 Agent 仍能收尾")
        self.assertEqual(traj.step_count, 1)
        self.assertFalse(traj.steps[0].ok)
        self.assertEqual(traj.steps[0].error_type, "exec_error")
        self.assertIn("模拟子 Agent 网络错误", traj.steps[0].observation)
        self.assertEqual(len(traj.subagents), 1)
        self.assertFalse(traj.subagents[0]["ok"])
        self.assertIsNone(traj.subagents[0]["trajectory"])

    def test_subagent_can_use_query_tools(self):
        llm = ScriptedLLM()
        llm.main_script = [
            msg(tool_calls=[tc("call_1", "spawn_subagent", {"task": "查一个数字"})]),
            msg(content="父 Agent 汇总"),
        ]
        llm.sub_script = [
            msg(tool_calls=[tc("sub_call_1", "search_report", {"query": "营业收入"})]),
            msg(content="子 Agent 拿到片段后的回答"),
        ]
        provider = FakeProvider()
        with patch.object(react.llm_client, "chat", llm):
            traj = asyncio.run(react.run_agent(
                "测试子 Agent 调工具", provider,
                max_steps=4, emit=lambda _e: None,
            ))
        self.assertEqual(provider.calls, [("search_report", {"query": "营业收入"})])
        sub_traj = traj.subagents[0]["trajectory"]
        self.assertEqual(sub_traj["step_count"], 1)
        self.assertEqual(sub_traj["steps"][0]["tool"], "search_report")
        self.assertTrue(sub_traj["steps"][0]["ok"])
        self.assertIn("片段结果", sub_traj["steps"][0]["observation"])
        self.assertEqual(llm.sub_calls[0]["tool_names"], ["search_report"])
        # 子 Agent 的工具调用不能占用父 Agent 的步数
        self.assertEqual(traj.step_count, 1)
        self.assertEqual(traj.steps[0].tool, "spawn_subagent")

    def test_empty_task_does_not_consume_quota(self):
        llm = ScriptedLLM()
        llm.main_script = [
            msg(tool_calls=[
                tc("call_bad", "spawn_subagent", {"task": "   "}),
                tc("call_ok", "spawn_subagent", {"task": "正常任务"}),
            ]),
            msg(content="完成"),
        ]
        llm.sub_script = [msg(content="子结果")]

        with patch.object(react.llm_client, "chat", llm):
            traj = asyncio.run(react.run_agent(
                "测试空任务", FunctionCallProvider(),
                max_steps=8, emit=lambda _e: None,
            ))

        self.assertFalse(traj.steps[0].ok)
        self.assertEqual(traj.steps[0].error_type, "bad_args")
        self.assertTrue(traj.steps[1].ok)
        self.assertEqual(len(traj.subagents), 1)
        self.assertEqual(traj.subagents[0]["id"], 1)

    def test_non_object_args_are_rejected(self):
        llm = ScriptedLLM()
        llm.main_script = [
            msg(tool_calls=[tc("call_1", "spawn_subagent", ["不是对象"])]),
            msg(content="完成"),
        ]
        with patch.object(react.llm_client, "chat", llm):
            traj = asyncio.run(react.run_agent(
                "测试坏参数", FunctionCallProvider(),
                max_steps=4, emit=lambda _e: None,
            ))
        self.assertFalse(traj.steps[0].ok)
        self.assertEqual(traj.steps[0].error_type, "bad_args")
        self.assertEqual(llm.sub_calls, [])
        self.assertEqual(traj.subagents, [])

    def test_no_tool_baseline_has_no_spawn_subagent(self):
        seen_tools = []

        def fake_chat(messages, tools=None, temperature=0.0):
            seen_tools.append(tools)
            return msg(content="基线回答"), {"prompt": 1, "completion": 1}

        with patch.object(react.llm_client, "chat", fake_chat):
            traj = asyncio.run(react.run_agent(
                "你好", react.NoToolProvider(), max_steps=2,
            ))
        self.assertEqual(seen_tools[0], [])
        self.assertEqual(traj.final_answer, "基线回答")
        self.assertEqual(traj.subagents, [])

    def test_runner_run_entrypoint(self):
        llm = ScriptedLLM()
        llm.main_script = [msg(content="直接回答")]
        with patch.object(react.llm_client, "chat", llm):
            traj = asyncio.run(run("你好", max_steps=2))
        self.assertEqual(traj.final_answer, "直接回答")


if __name__ == "__main__":
    unittest.main()
