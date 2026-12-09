"""计算工具的边界测试与 Function Call 调用链测试，不使用外部模型或网络。"""

import asyncio
import json
import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from harness import react
from modes.function_call.runner import run
from tools import registry


class CalculationToolsTest(unittest.TestCase):
    def setUp(self):
        # 避免用户终端中的离线回放或失败注入影响真实本地计算。
        self.mock_mode = patch("tools.registry.mock_store.enabled", return_value=False)
        self.mock_mode.start()
        self.addCleanup(self.mock_mode.stop)

    def dispatch(self, name, args):
        result = registry.dispatch(name, args)
        self.assertEqual(set(result), {"ok", "content", "error_type", "latency_ms", "data"})
        self.assertGreaterEqual(result["latency_ms"], 0)
        json.dumps(result, allow_nan=False)
        return result

    def test_arithmetic_precedence_parentheses_and_power(self):
        for expression, expected in [("2 + 3 * 4", 14), ("(2 + 3) * 4", 20),
                                     ("-2 ** 2", -4), ("2 ** -3", 0.125),
                                     ("1500 * 200 + 50", 300050)]:
            with self.subTest(expression=expression):
                result = self.dispatch("calculate_expression", {"expression": expression})
                self.assertTrue(result["ok"])
                self.assertEqual(result["data"]["result"], expected)

    def test_invalid_and_non_arithmetic_expressions(self):
        for expression in ["", "1 +", "1 / 0", "0 ** -1", "2 ^ 3", "True + 1",
                           "float('inf')", "__import__('os').getcwd()", "(1).__class__",
                           "[1, 2]", "(-1) ** 0.5", "2 ** 101", "1e100 * 10",
                           "1+" * 100 + "1", "1" * 501, None]:
            with self.subTest(expression=expression):
                result = self.dispatch("calculate_expression", {"expression": expression})
                self.assertFalse(result["ok"])
                self.assertEqual(result["error_type"], "exec_error")
                self.assertIsNone(result["data"])

    def test_population_statistics(self):
        result = self.dispatch("summarize_numbers", {"numbers": [90, 92, 91]})
        self.assertTrue(result["ok"])
        data = result["data"]
        self.assertEqual((data["count"], data["mean"], data["minimum"], data["maximum"]), (3, 91, 90, 92))
        self.assertAlmostEqual(data["population_stddev"], math.sqrt(2 / 3))
        self.assertIn("总体", result["content"])

    def test_single_value_statistics(self):
        result = self.dispatch("summarize_numbers", {"numbers": [-5]})
        self.assertEqual(result["data"]["mean"], -5)
        self.assertEqual(result["data"]["population_stddev"], 0)

    def test_statistics_reject_empty_mixed_or_nonfinite_inputs(self):
        for numbers in [[], "1,2", [1, "2"], [True], [None], [math.nan], [math.inf], [1] * 1001]:
            with self.subTest(numbers=str(numbers)[:60]):
                self.assertFalse(self.dispatch("summarize_numbers", {"numbers": numbers})["ok"])

    def test_percentage_increase_decrease_and_no_change(self):
        for start, end, expected in [(100, 115, 15), (100, 80, -20), (100, 100, 0),
                                      (-100, -80, -20)]:
            with self.subTest(start=start, end=end):
                result = self.dispatch("calculate_percentage_change", {"start_value": start, "end_value": end})
                self.assertTrue(result["ok"])
                self.assertAlmostEqual(result["data"]["percentage_change"], expected)
                self.assertEqual(result["data"]["change"], end - start)

    def test_percentage_reject_zero_and_invalid_baseline(self):
        for start in [0, False, "100", math.nan, math.inf]:
            with self.subTest(start=start):
                self.assertFalse(self.dispatch("calculate_percentage_change", {"start_value": start, "end_value": 115})["ok"])

    def test_missing_or_extra_parameters_return_failure(self):
        for name, args in [("calculate_expression", {}), ("summarize_numbers", {"values": [1, 2]}),
                           ("calculate_percentage_change", {"start_value": 100}),
                           ("calculate_expression", {"expression": "1+2", "extra": 1})]:
            with self.subTest(name=name, args=args):
                self.assertFalse(self.dispatch(name, args)["ok"])

    def test_all_three_tools_are_exposed_and_executable(self):
        names = {item["function"]["name"] for item in registry.get_specs()}
        expected = {"calculate_expression", "summarize_numbers", "calculate_percentage_change"}
        self.assertTrue(expected <= names)
        self.assertTrue(expected <= registry.TOOL_IMPLS.keys())
        self.assertEqual(len(names), len(registry.get_specs()))

    def test_function_call_returns_real_tool_results_to_model(self):
        def tool_call(identifier, name, args):
            return SimpleNamespace(id=identifier, function=SimpleNamespace(name=name, arguments=json.dumps(args)))

        replies = [
            SimpleNamespace(content="", tool_calls=[tool_call("stats", "summarize_numbers", {"numbers": [90, 92, 91]})]),
            SimpleNamespace(content="", tool_calls=[
                tool_call("diff", "calculate_expression", {"expression": "91 - 88"}),
                tool_call("growth", "calculate_percentage_change", {"start_value": 88, "end_value": 91}),
            ]),
            SimpleNamespace(content="平均准确率为 91%，比基线高 3 个百分点，相对提升约 3.4091%。", tool_calls=None),
        ]
        observed = []

        def fake_chat(messages, tools=None):
            self.assertTrue({"calculate_expression", "summarize_numbers", "calculate_percentage_change"}
                            <= {tool["function"]["name"] for tool in tools})
            tool_messages = [message for message in messages if message["role"] == "tool"]
            if len(observed) == 1:
                self.assertEqual(tool_messages[-1]["tool_call_id"], "stats")
                self.assertIn("平均值 91.0", tool_messages[-1]["content"])
            if len(observed) == 2:
                self.assertEqual([message["tool_call_id"] for message in tool_messages], ["stats", "diff", "growth"])
                self.assertIn("91 - 88 = 3", tool_messages[1]["content"])
                self.assertIn("3.409", tool_messages[2]["content"])
            reply = replies[len(observed)]
            observed.append(True)
            return reply, {"prompt": 10, "completion": 5}

        events = []
        with patch.object(react.llm_client, "chat", side_effect=fake_chat):
            trajectory = asyncio.run(run("统计准确率并比较基线", emit=events.append))
        self.assertEqual(trajectory.step_count, 3)
        self.assertTrue(all(step.ok for step in trajectory.steps))
        self.assertEqual(trajectory.final_answer, replies[-1].content)
        self.assertEqual(events[-1]["type"], "final")
        self.assertEqual(len(observed), 3)

    def test_function_call_returns_tool_failure_to_model(self):
        call = SimpleNamespace(id="zero", function=SimpleNamespace(name="calculate_expression", arguments='{"expression": "1 / 0"}'))
        count = 0

        def fake_chat(messages, tools=None):
            nonlocal count
            count += 1
            if count == 1:
                return SimpleNamespace(content="", tool_calls=[call]), {}
            self.assertEqual(messages[-1]["role"], "tool")
            self.assertIn("除数不能为 0", messages[-1]["content"])
            return SimpleNamespace(content="无法计算：除数不能为 0。", tool_calls=None), {}

        with patch.object(react.llm_client, "chat", side_effect=fake_chat):
            trajectory = asyncio.run(run("计算 1 / 0"))
        self.assertFalse(trajectory.steps[0].ok)
        self.assertIn("除数不能为 0", trajectory.final_answer)


if __name__ == "__main__":
    unittest.main()
