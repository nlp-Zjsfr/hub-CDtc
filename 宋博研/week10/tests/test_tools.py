"""离线单元测试（不联网、不调模型）：解析器、工具分发、循环。"""
import base64
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent import tools, web  # noqa: E402
from agent.loop import run_agent  # noqa: E402


class TestWebParsing(unittest.TestCase):
    def test_decode_bing_url(self):
        real = "https://www.python.org/"
        enc = base64.urlsafe_b64encode(real.encode()).decode().rstrip("=")
        href = f"https://www.bing.com/ck/a?!&&p=abc&u=a1{enc}&ntb=1"
        self.assertEqual(web._decode_bing_url(href), real)

    def test_decode_direct_url_unchanged(self):
        self.assertEqual(web._decode_bing_url("https://example.com/a"), "https://example.com/a")

    def test_parse_bing_html(self):
        enc = base64.urlsafe_b64encode(b"https://example.com/page").decode().rstrip("=")
        page = (
            '<ol id="b_results">'
            '<li class="b_algo"><h2><a href="https://www.bing.com/ck/a?u=a1' + enc + '">标题 A</a></h2>'
            '<p>摘要 A &amp; 内容</p></li>'
            '<li class="b_algo"><h2><a href="https://direct.example/x">标题 B</a></h2>'
            '<p>摘要 B</p></li>'
            '</ol>'
        )
        out = web.parse_bing_html(page, max_results=5)
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0]["title"], "标题 A")
        self.assertEqual(out[0]["url"], "https://example.com/page")
        self.assertEqual(out[0]["snippet"], "摘要 A & 内容")
        self.assertEqual(out[1]["url"], "https://direct.example/x")

    def test_html_to_text(self):
        title, text = web.html_to_text(
            "<html><head><title>示例</title><style>p{color:red}</style></head>"
            "<body><script>alert(1)</script><h1>你好</h1><p>世界</p></body></html>"
        )
        self.assertEqual(title, "示例")
        self.assertIn("你好", text)
        self.assertIn("世界", text)
        self.assertNotIn("alert", text)
        self.assertNotIn("color", text)

    def test_fetch_page_rejects_non_http(self):
        res = web.fetch_page("file:///etc/passwd")
        self.assertFalse(res["ok"])
        self.assertIn("http", res["error"])


class TestDispatch(unittest.TestCase):
    def test_unknown_tool(self):
        res = tools.dispatch("nope", {})
        self.assertFalse(res["ok"])
        self.assertIn("未知工具", res["content"])

    def test_web_search_formats_results(self):
        fake = [{"title": "T", "url": "https://e.com", "snippet": "S"}]
        with mock.patch.object(web, "web_search", return_value=fake):
            res = tools.dispatch("web_search", {"query": "x"})
        self.assertTrue(res["ok"])
        self.assertIn("https://e.com", res["content"])
        self.assertIn("T", res["content"])

    def test_read_page_formats_result(self):
        fake = {"ok": True, "url": "https://e.com", "title": "E", "text": "hello", "error": ""}
        with mock.patch.object(web, "fetch_page", return_value=fake):
            res = tools.dispatch("read_page", {"url": "https://e.com"})
        self.assertTrue(res["ok"])
        self.assertIn("标题：E", res["content"])
        self.assertIn("hello", res["content"])

    def test_read_page_error(self):
        fake = {"ok": False, "url": "x", "title": "", "text": "", "error": "boom"}
        with mock.patch.object(web, "fetch_page", return_value=fake):
            res = tools.dispatch("read_page", {"url": "x"})
        self.assertFalse(res["ok"])
        self.assertIn("boom", res["content"])


class _FakeBlock:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class _FakeResp:
    def __init__(self, stop_reason, content):
        self.stop_reason = stop_reason
        self.content = content


class _FakeClient:
    """按脚本返回响应的假客户端，用来离线测试循环。"""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []
        self.messages = types.SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return self.responses.pop(0)


class TestLoop(unittest.TestCase):
    def test_tool_use_then_answer(self):
        tool_block = _FakeBlock(type="tool_use", id="t1", name="web_search", input={"query": "x"})
        r1 = _FakeResp("tool_use", [tool_block])
        r2 = _FakeResp("end_turn", [_FakeBlock(type="text", text="最终答案")])
        client = _FakeClient([r1, r2])
        with mock.patch.object(tools, "dispatch", return_value={"ok": True, "content": "结果", "latency_ms": 1}):
            traj = run_agent("问题", max_steps=3, client=client, model="claude-sonnet-5-5")
        self.assertEqual(traj.final_answer, "最终答案")
        self.assertEqual(len(traj.steps), 1)
        self.assertEqual(traj.steps[0].tool, "web_search")
        self.assertEqual(len(client.calls), 2)
        # 第二次调用时 messages 里应已有 assistant(tool_use) 和 user(tool_result)
        msgs = client.calls[1]["messages"]
        self.assertEqual([m["role"] for m in msgs], ["user", "assistant", "user"])

    def test_max_steps_forced_summary(self):
        tool_block = _FakeBlock(type="tool_use", id="t1", name="web_search", input={"query": "x"})
        client = _FakeClient([
            _FakeResp("tool_use", [tool_block]),
            _FakeResp("end_turn", [_FakeBlock(type="text", text="总结")]),
        ])
        with mock.patch.object(tools, "dispatch", return_value={"ok": True, "content": "结果", "latency_ms": 1}):
            traj = run_agent("问题", max_steps=1, client=client, model="claude-sonnet-5-5")
        self.assertEqual(traj.final_answer, "总结")
        self.assertEqual(len(traj.steps), 1)


if __name__ == "__main__":
    unittest.main()
