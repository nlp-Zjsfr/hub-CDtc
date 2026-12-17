"""离线测试。所有搜索结果和模型回复均由测试构造。"""
from contextlib import redirect_stdout
import io
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from agent import Evidence, SearchTool, parse_rss, rerank, rewrite, run_llm, run_rules

A = Evidence("RAG", "检索增强生成结合了信息检索和文本生成", "https://a.example/doc")
B = Evidence("检索增强生成", "RAG 可参考外部资料", "https://b.example/doc")


class RetrievalTests(unittest.TestCase):
    def test_rewrite(self):
        self.assertEqual(rewrite("什么是检索增强生成 RAG？"), ["检索增强生成 RAG", "RAG 检索增强生成"])
        with self.assertRaises(ValueError):
            rewrite("？？？")

    def test_parse(self):
        item = "<item><title>A</title><description>&lt;b&gt;RAG&lt;/b&gt;</description><link>{}</link></item>"
        links = ["https://a.example/doc", "https://a.example/doc#p2", "file:///local"]
        rss = "<rss><channel>" + "".join(item.format(url) for url in links) + "</channel></rss>"
        self.assertEqual(parse_rss(rss.encode()), [Evidence("A", "RAG", A.url)])

    def test_fusion(self):
        rows = rerank([[A, B], [B]], "RAG")
        self.assertEqual(rows[0][2], B)
        self.assertAlmostEqual(rows[0][1], 1 / 62 + 1 / 61)

    def test_coverage(self):
        partial = Evidence("RAG", "只包含缩写", "https://c.example")
        rows = rerank([[partial, A]], "检索增强生成 RAG")
        self.assertEqual(rows[0][2], A)
        self.assertFalse(rerank([[A]], "天气"))


class AgentTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        capture = redirect_stdout(io.StringIO())
        capture.__enter__()
        self.addCleanup(capture.__exit__, None, None, None)

    async def test_early_stop(self):
        search = Mock(return_value=[A, B])
        answer = await run_rules(SearchTool("RAG", search))
        self.assertIn("[2]", answer)
        search.assert_called_once_with("RAG")

    async def test_retry(self):
        search = Mock(side_effect=[[], [A]])
        self.assertIn(A.snippet, await run_rules(SearchTool("RAG", search)))
        self.assertEqual([call.args[0] for call in search.call_args_list], ["RAG", "RAG 介绍"])

    async def test_failure(self):
        search = Mock(side_effect=[TimeoutError(), []])
        self.assertEqual(await run_rules(SearchTool("RAG", search)), "")
        self.assertEqual(search.call_count, 2)

    async def test_tool_boundary(self):
        search = Mock(return_value=[A])
        tool = SearchTool("RAG", search)
        args = {"query": "RAG"}
        self.assertFalse((await tool.call("other", args))["ok"])
        self.assertFalse((await tool.call(tool.name, {"query": "other"}))["ok"])
        self.assertTrue((await tool.call(tool.name, args))["ok"])
        self.assertFalse((await tool.call(tool.name, args))["ok"])
        search.assert_called_once()

    async def test_model_roundtrip(self):
        function = SimpleNamespace(name="web_search", arguments=json.dumps({"query": "RAG"}))
        call = SimpleNamespace(id="step1", function=function)

        def chat(messages, tools):
            if len(messages) == 2:
                self.assertEqual(tools[0]["function"]["name"], "web_search")
                return SimpleNamespace(tool_calls=[call], content=None)
            self.assertEqual(messages[-1]["tool_call_id"], "step1")
            self.assertEqual(json.loads(messages[-1]["content"])[0]["摘要"], A.snippet)
            return SimpleNamespace(tool_calls=[], content="检索和生成结合 [1]")

        tool = SearchTool("RAG", lambda query: [A])
        self.assertIn("[1]", await run_llm("RAG", tool, chat))

    async def test_unverified_answer(self):
        for answer in ["没有引用", "无效引用 [9]"]:
            chat = Mock(return_value=SimpleNamespace(tool_calls=[], content=answer))
            self.assertEqual(await run_llm("RAG", SearchTool("RAG", lambda q: []), chat), "")


if __name__ == "__main__":
    unittest.main()
