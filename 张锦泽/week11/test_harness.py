import copy
import json
import tempfile
import unittest
from pathlib import Path
from harness import discover, run, run_with_model


class SkillTests(unittest.TestCase):
    def setUp(self):
        self.skill = discover()["performance-version-compare"]
        self.data = json.loads((Path(__file__).parent / "examples/sample.json").read_text(encoding="utf-8"))

    def execute(self, data):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.json"
            path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            return run(self.skill, path)

    def test_report(self):
        report = self.execute(self.data)
        self.assertIn("虚构教学示例", report)
        self.assertIn("-0.80s（-5.33%）", report)
        self.assertIn("+3.00次（+30.00%）", report)
        self.assertIn("需复核：BigJank/10min", report)
        self.assertIn("基本持平", report)

    def test_zero_and_missing(self):
        data = copy.deepcopy(self.data)
        data["baseline"]["metrics"]["jank"] = 0
        data["candidate"]["metrics"]["avg_memory"] = None
        report = self.execute(data)
        self.assertIn("基准为0，百分比不适用", report)
        self.assertIn("Avg(Memory)：** 数据缺失", report)

    def test_model_tool_protocol(self):
        calls = []
        def mock(messages, tools, choice):
            calls.append(choice)
            self.assertIn("性能版本对比", messages[0]["content"])
            self.assertEqual(tools[0]["function"]["name"], "run_skill")
            if choice == "required":
                return {"role": "assistant", "content": None, "tool_calls": [
                    {"id": "test-call", "type": "function",
                     "function": {"name": "run_skill", "arguments": "{}"}}]}
            self.assertEqual(messages[-1]["tool_call_id"], "test-call")
            self.assertIn("BigJank/10min", messages[-1]["content"])
            return {"role": "assistant", "content": "模拟摘要，不是真实模型推理"}
        report, summary = run_with_model(self.skill, Path(__file__).parent / "examples/sample.json", mock)
        self.assertIn("需复核：BigJank/10min", report)
        self.assertIn("模拟摘要", summary)
        self.assertEqual(calls, ["required", "none"])

    def test_scope_mismatch(self):
        data = copy.deepcopy(self.data)
        data["candidate"]["memory_scope"] = "PSS+swap"
        with self.assertRaisesRegex(RuntimeError, "memory_scope"):
            self.execute(data)


if __name__ == "__main__":
    unittest.main()
