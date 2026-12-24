"""Offline tests. The fixture never represents actual web results."""
import unittest
from agent import run_agent


class AgentTests(unittest.TestCase):
    def test_search_tool_and_citations(self):
        def mock(payload):
            self.assertEqual(payload["tools"][0]["type"], "web_search")
            self.assertTrue(payload["tools"][0]["external_web_access"])
            self.assertEqual(payload["tool_choice"], "required")
            return {"status": "completed", "output": [
                {"type": "web_search_call", "status": "completed"},
                {"type": "message", "content": [{"type": "output_text",
                  "text": "这是测试回答，不是真实搜索结果。",
                  "annotations": [{"type": "url_citation",
                                   "url": "https://example.com", "title": "测试来源"}]}]}
            ]}
        result = run_agent("测试问题", "test-model", mock)
        self.assertIn("https://example.com", result)
        self.assertIn("已完成的搜索工具调用：1", result)

    def test_unsearched_answer_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "联网搜索"):
            run_agent("问题", "test-model", lambda _: {"status": "completed", "output": []})

    def test_missing_citation_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "引用"):
            run_agent("问题", "test-model", lambda _: {"status": "completed", "output": [
                {"type": "web_search_call", "status": "completed"},
                {"type": "message", "content": [{"type": "output_text", "text": "无引用"}]}
            ]})


if __name__ == "__main__":
    unittest.main()
