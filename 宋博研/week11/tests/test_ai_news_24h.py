"""离线单元测试：不联网、不调模型。

覆盖：RSS/Atom 解析、时间解析、24 小时时间窗、URL/标题去重、分类、日报渲染、
管线端到端（注入假 fetcher）、CLI 时间参数、配置校验与「自包含」约束。
运行：cd week11/homework && python -m unittest discover -s tests -v
"""

import ast
import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = Path(__file__).resolve().parent / "fixtures"
sys.path.insert(0, str(ROOT))

from ai_news_24h import config, curate, feeds, pipeline, render  # noqa: E402
from ai_news_24h.cli import parse_now_arg  # noqa: E402
from ai_news_24h.curate import (  # noqa: E402
    canonical_url,
    classify,
    dedupe,
    filter_window,
    group_by_category,
    limit_per_source,
    normalize_title,
)

UTC = timezone.utc
NOW = datetime(2026, 12, 21, 13, 0, 0, tzinfo=UTC)  # 2026-12-21 21:00 Asia/Shanghai

SRC_A = {
    "id": "a", "name": "Source A", "url": "https://a.example/feed",
    "kind": "official", "weight": 100,
}
SRC_B = {
    "id": "b", "name": "Source B", "url": "https://b.example/feed",
    "kind": "media", "weight": 50,
}
SRC_FAIL = {"id": "c", "name": "Broken Source", "url": "https://c.example/feed", "weight": 10}


def _item(**kw):
    base = {
        "title": "Some AI news",
        "url": "https://example.com/news/1",
        "summary": "",
        "published": NOW - timedelta(hours=1),
        "source_id": "a",
        "source": "Source A",
        "kind": "media",
        "weight": 50,
    }
    base.update(kw)
    return base


class TestParsing(unittest.TestCase):
    def test_strip_html(self):
        self.assertEqual(
            feeds.strip_html("<p>OpenAI <b>launches</b> &amp; ships&nbsp;today.</p>"),
            "OpenAI launches & ships today.",
        )
        self.assertEqual(feeds.strip_html(""), "")
        self.assertEqual(feeds.strip_html(None), "")

    def test_parse_datetime_variants(self):
        cases = {
            "Mon, 21 Dec 2026 08:30:00 +0000": datetime(2026, 12, 21, 8, 30, tzinfo=UTC),
            "Mon, 21 Dec 2026 03:30:00 -0500": datetime(2026, 12, 21, 8, 30, tzinfo=UTC),
            "Mon, 21 Dec 2026 08:30:00 GMT": datetime(2026, 12, 21, 8, 30, tzinfo=UTC),
            "2026-12-21T09:15:00+08:00": datetime(2026, 12, 21, 1, 15, tzinfo=UTC),
            "2026-12-21T08:30:00Z": datetime(2026, 12, 21, 8, 30, tzinfo=UTC),
            "2026-12-21T08:30:00": datetime(2026, 12, 21, 8, 30, tzinfo=UTC),
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                dt = feeds.parse_datetime(raw)
                self.assertEqual(dt, expected)
                self.assertEqual(dt.tzinfo, UTC)
        for bad in ("", "   ", None, "not a date", "2026-13-40T99:99:99Z"):
            with self.subTest(bad=bad):
                self.assertIsNone(feeds.parse_datetime(bad))

    def test_parse_rss(self):
        xml = (FIXTURES / "rss.xml").read_text(encoding="utf-8")
        items, skipped = feeds.parse_feed_with_stats(xml, SRC_A)
        self.assertEqual(len(items), 5)
        self.assertEqual(skipped, 1)  # 缺标题的那条
        first = items[0]
        self.assertEqual(first["title"], "OpenAI launches GPT-6 model")
        self.assertIn("utm_source=rss", first["url"])
        self.assertEqual(first["summary"], "OpenAI launches & ships GPT-6 today.")
        self.assertEqual(first["published"], datetime(2026, 12, 21, 8, 30, tzinfo=UTC))
        self.assertEqual(first["source"], "Source A")
        self.assertEqual(first["weight"], 100)
        self.assertIsNone(items[2]["published"])  # 无日期条目保留，交给时间窗剔除

    def test_parse_atom_prefers_published_and_alternate_link(self):
        xml = (FIXTURES / "atom.xml").read_text(encoding="utf-8")
        items, skipped = feeds.parse_feed_with_stats(xml, SRC_B)
        self.assertEqual(len(items), 4)
        self.assertEqual(skipped, 0)
        first = items[0]
        self.assertEqual(first["title"], "EU regulators open investigation into AI model providers")
        self.assertEqual(first["url"], "https://b.example/eu-probe")  # 跳过 rel=self
        self.assertEqual(first["published"], datetime(2026, 12, 21, 1, 15, tzinfo=UTC))
        self.assertEqual(first["summary"], "Antitrust probe opens today.")
        # 没有 published 时退回 updated
        self.assertEqual(items[1]["published"], datetime(2026, 12, 21, 2, 0, tzinfo=UTC))
        self.assertEqual(items[1]["url"], "https://b.example/agent-framework")

    def test_parse_feed_plain_list_wrapper(self):
        xml = (FIXTURES / "rss.xml").read_text(encoding="utf-8")
        self.assertEqual(len(feeds.parse_feed(xml, SRC_A)), 5)

    def test_parse_bad_xml_raises(self):
        with self.assertRaises(Exception):
            feeds.parse_feed("<rss><channel>", SRC_A)

    def test_parse_unsupported_root_raises(self):
        with self.assertRaises(ValueError):
            feeds.parse_feed("<html></html>", SRC_A)

    def test_parse_empty_feed_and_long_summary_truncated(self):
        self.assertEqual(feeds.parse_feed("<rss><channel></channel></rss>", SRC_A), [])
        long_desc = "x" * 500
        xml = f"""<rss><channel><item>
          <title>T</title><link>https://a.example/t</link>
          <description>{long_desc}</description>
          <pubDate>Mon, 21 Dec 2026 08:00:00 +0000</pubDate>
        </item></channel></rss>"""
        items = feeds.parse_feed(xml, SRC_A)
        self.assertEqual(len(items[0]["summary"]), feeds.SUMMARY_MAX_CHARS)
        self.assertTrue(items[0]["summary"].endswith("…"))

    def test_parse_rdf_and_guid_fallback(self):
        rdf = """<?xml version="1.0"?>
        <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" xmlns="http://purl.org/rss/1.0/">
          <item>
            <title>RDF story</title>
            <link>https://rdf.example/a</link>
            <pubDate>Mon, 21 Dec 2026 08:00:00 +0000</pubDate>
          </item>
        </rdf:RDF>"""
        items = feeds.parse_feed(rdf, SRC_A)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["url"], "https://rdf.example/a")
        no_link = """<rss><channel><item>
          <title>GUID link</title><guid>https://guid.example/x</guid>
        </item></channel></rss>"""
        items = feeds.parse_feed(no_link, SRC_A)
        self.assertEqual(items[0]["url"], "https://guid.example/x")


class TestWindowAndDedupe(unittest.TestCase):
    def test_window_boundaries_inclusive(self):
        start = NOW - timedelta(hours=24)
        items = [
            _item(title="start", published=start),
            _item(title="end", published=NOW),
            _item(title="before", published=start - timedelta(seconds=1)),
            _item(title="after", published=NOW + timedelta(seconds=1)),
            _item(title="undated", published=None),
        ]
        kept, stats = filter_window(items, start, NOW)
        self.assertEqual([i["title"] for i in kept], ["start", "end"])
        self.assertEqual(stats, {"undated": 1, "too_old": 1, "too_new": 1})

    def test_canonical_url(self):
        a = canonical_url("https://Example.com:443/News/GPT6/?utm_source=x&utm_medium=y&id=2#top")
        self.assertEqual(a, "https://example.com:443/News/GPT6?id=2")
        self.assertEqual(
            canonical_url("https://example.com/news/gpt6/?fbclid=abc"),
            canonical_url("https://example.com/news/gpt6/"),
        )
        self.assertEqual(canonical_url(""), "")

    def test_normalize_title(self):
        self.assertEqual(normalize_title("OpenAI Launches GPT-6 Model!"), "openailaunchesgpt6model")
        self.assertEqual(normalize_title("  openai   launches gpt-6 model "), "openailaunchesgpt6model")
        self.assertEqual(normalize_title(""), "")

    def test_dedupe_by_url_and_title(self):
        items = [
            _item(title="OpenAI launches GPT-6", url="https://a.example/gpt6?utm_source=x",
                  source="Source B", source_id="b", weight=50),
            _item(title="OpenAI launches GPT-6", url="https://a.example/gpt6",
                  source="Source A", source_id="a", weight=100),
            _item(title="OpenAI Launches GPT-6!", url="https://other.example/story",
                  source="Source C", source_id="c", weight=80),
            _item(title="Different story", url="https://a.example/other", weight=100),
        ]
        out, merged = dedupe(items)
        self.assertEqual(merged, 2)
        self.assertEqual(len(out), 2)
        primary = next(i for i in out if "GPT-6" in i["title"])
        self.assertEqual(primary["source"], "Source A")  # 权重最高
        self.assertEqual(primary["url"], "https://a.example/gpt6")
        # B 与 A 同链接（去掉跟踪参数后），C 与 A 同归一化标题，两者都记入 also
        self.assertEqual(primary["also"], ["Source C", "Source B"])

    def test_dedupe_same_weight_keeps_earlier(self):
        items = [
            _item(title="Same title", url="https://late.example/x", published=NOW - timedelta(hours=1),
                  source="Late", weight=50),
            _item(title="Same title", url="https://early.example/x", published=NOW - timedelta(hours=2),
                  source="Early", weight=50),
        ]
        out, merged = dedupe(items)
        self.assertEqual(merged, 1)
        self.assertEqual(out[0]["source"], "Early")
        self.assertEqual(out[0]["also"], ["Late"])

    def test_limit_per_source_keeps_latest(self):
        items = [
            _item(title=f"t{i}", source_id="a", published=NOW - timedelta(hours=i + 1))
            for i in range(4)
        ] + [_item(title="b1", source_id="b", published=NOW - timedelta(hours=1))]
        kept, dropped = limit_per_source(items, 2, {"b": 5})
        self.assertEqual(dropped, 2)
        self.assertEqual(sorted(i["title"] for i in kept), ["b1", "t0", "t1"])


class TestClassify(unittest.TestCase):
    def test_english_and_chinese_keywords(self):
        cases = [
            (_item(title="OpenAI launches new model"), "model_product"),
            (_item(title="A new open-source agent framework ships"), "model_product"),
            (_item(title="大模型发布：新一代推理模型上线"), "model_product"),
            (_item(title="Nvidia raises $5B funding for AI chips"), "funding_business"),
            (_item(title="AI 初创公司完成 10 亿元融资"), "funding_business"),
            (_item(title="EU regulators open investigation into AI providers"), "policy_safety"),
            (_item(title="US Senate passes new chip export controls"), "policy_safety"),
            (_item(title="Actor closes show with a plea for AI guardrails"), "policy_safety"),
            (_item(title="网信办发布生成式 AI 监管新规"), "policy_safety"),
            (_item(title="New paper benchmarks LLM reasoning"), "research"),
            (_item(title="最新论文：多模态推理基准评测"), "research"),
            (_item(title="Weekly roundup of industry chatter"), "industry_other"),
        ]
        for item, expected in cases:
            with self.subTest(title=item["title"]):
                self.assertEqual(classify(item), expected)

    def test_research_source_kind_is_forced(self):
        item = _item(title="OpenAI launches new model", kind="research")
        self.assertEqual(classify(item), "research")

    def test_word_boundary_avoids_false_positive(self):
        # "capital" 里包含 "api"，不能被当成模型/产品类
        item = _item(title="Startup capital news", summary="business commentary")
        self.assertEqual(classify(item), "industry_other")

    def test_group_order_and_sorting(self):
        items = [
            _item(title="Low weight model release", weight=10, source_id="b", source="B"),
            _item(title="High weight model launch", weight=90, source_id="a", source="A"),
            _item(title="Funding round", weight=50),
        ]
        grouped = group_by_category(items)
        self.assertEqual(list(grouped.keys()),
                         ["model_product", "funding_business", "policy_safety", "research", "industry_other"])
        model = grouped["model_product"]
        self.assertEqual([i["weight"] for i in model], [90, 10])
        self.assertEqual(model[0]["category"], "model_product")


class TestRenderAndPipeline(unittest.TestCase):
    def _cfg(self):
        return {
            "timezone": "Asia/Shanghai",
            "window_hours": 24,
            "limit_per_source": 20,
            "timeout": 1,
            "sources": [SRC_A, SRC_B, SRC_FAIL],
        }

    def _fetcher(self, source, timeout):
        if source["id"] == "a":
            return (FIXTURES / "rss.xml").read_text(encoding="utf-8")
        if source["id"] == "b":
            return (FIXTURES / "atom.xml").read_text(encoding="utf-8")
        raise RuntimeError("HTTP 503: service unavailable")

    def test_collect_counts_and_dedupe(self):
        data = pipeline.collect(self._cfg(), NOW, fetcher=self._fetcher)
        s = data["stats"]
        self.assertEqual(s["sources_total"], 3)
        self.assertEqual(s["sources_ok"], 2)
        self.assertEqual(s["invalid"], 1)
        self.assertEqual(s["undated"], 1)
        self.assertEqual(s["too_old"], 1)
        self.assertEqual(s["too_new"], 1)
        self.assertEqual(s["in_window"], 6)
        self.assertEqual(s["merged"], 2)
        self.assertEqual(s["unique"], 4)
        self.assertEqual(len(data["failed_sources"]), 1)
        self.assertEqual(data["failed_sources"][0]["name"], "Broken Source")
        self.assertIn("HTTP 503", data["failed_sources"][0]["error"])

        titles = {i["title"] for i in data["items"]}
        self.assertEqual(titles, {
            "OpenAI launches GPT-6 model",
            "Nvidia raises $5B funding for AI chips",
            "EU regulators open investigation into AI model providers",
            "New open-source agent framework ships",
        })
        gpt = next(i for i in data["items"] if i["title"] == "OpenAI launches GPT-6 model")
        self.assertEqual(gpt["source"], "Source A")
        self.assertEqual(gpt["also"], ["Source B"])

    def test_render_report_contents(self):
        data = pipeline.collect(self._cfg(), NOW, fetcher=self._fetcher)
        md = render.render_report(data)
        self.assertIn("# AI 圈 24 小时新闻日报 · 2026-12-21", md)
        self.assertIn("时间窗：2026-12-20 21:00 — 2026-12-21 21:00（Asia/Shanghai，UTC+08:00）", md)
        self.assertIn("采集：2/3 个源成功 · 窗口内 6 条 → 去重后 4 条", md)
        self.assertIn("## 重点速览", md)
        self.assertIn("## 模型与产品（2）", md)
        self.assertIn("## 融资与商业（1）", md)
        self.assertIn("## 政策、监管与安全（1）", md)
        self.assertNotIn("## 研究与论文", md)  # 空分类不输出
        self.assertIn("[OpenAI launches GPT-6 model](https://a.example/news/gpt6?utm_source=rss&utm_medium=feed)", md)
        self.assertIn("另见：Source B", md)
        self.assertIn("## 未覆盖的源", md)
        self.assertIn("- Broken Source：RuntimeError: HTTP 503", md)
        self.assertIn("## 采集自检", md)
        self.assertIn("抓取成功：2/3 个源", md)
        # 窗口外/无日期的旧条目不出现
        for bad in ("Old news should be filtered", "Undated item", "Future dated entry"):
            self.assertNotIn(bad, md)

    def test_render_empty_window(self):
        cfg = self._cfg()
        data = pipeline.collect(cfg, NOW, fetcher=lambda s, t: (_ for _ in ()).throw(RuntimeError("offline")))
        md = render.render_report(data)
        self.assertIn("时间窗内没有采集到新闻", md)
        self.assertIn("抓取成功：0/3 个源", md)
        self.assertEqual(data["stats"]["unique"], 0)

    def test_collect_bad_arguments(self):
        with self.assertRaises(ValueError):
            pipeline.collect(self._cfg(), datetime(2026, 12, 21, 13, 0, tzinfo=None), fetcher=self._fetcher)
        with self.assertRaises(ValueError):
            pipeline.collect(self._cfg(), NOW, window_hours=0, fetcher=self._fetcher)
        with self.assertRaises(ValueError):
            pipeline.collect(self._cfg(), NOW, limit_per_source=-1, fetcher=self._fetcher)
        with self.assertRaises(ValueError):
            pipeline.collect(self._cfg(), NOW, tz_name="Mars/Olympus", fetcher=self._fetcher)

    def test_collect_zero_sources(self):
        cfg = {"timezone": "Asia/Shanghai", "window_hours": 24, "sources": []}
        data = pipeline.collect(cfg, NOW, fetcher=self._fetcher)
        self.assertEqual(data["stats"]["sources_total"], 0)
        self.assertEqual(data["stats"]["unique"], 0)
        md = render.render_report(data)
        self.assertIn("时间窗内没有采集到新闻", md)

    def test_render_escapes_brackets_and_handles_missing_summary(self):
        data = pipeline.collect(self._cfg(), NOW, fetcher=self._fetcher)
        data["items"][0]["title"] = "Odd [bracket] title"
        data["items"][0]["summary"] = ""
        md = render.render_report(data)
        self.assertIn("[Odd \\[bracket\\] title](", md)

    def test_cli_bad_args_return_2(self):
        import io
        from contextlib import redirect_stderr
        from ai_news_24h import cli

        buf = io.StringIO()
        with redirect_stderr(buf):
            self.assertEqual(cli.main(["--now", "yesterday", "--no-save"]), 2)
        with redirect_stderr(io.StringIO()):
            self.assertEqual(cli.main(["--sources", "/nonexistent/sources.json", "--no-save"]), 2)
        with redirect_stderr(io.StringIO()):
            self.assertEqual(cli.main(["--now", "2026-12-21", "--window-hours", "0", "--no-save"]), 2)

    def test_write_report_and_self_contained_defaults(self):
        data = pipeline.collect(self._cfg(), NOW, fetcher=self._fetcher)
        with tempfile.TemporaryDirectory() as tmp:
            path = pipeline.write_report(data, tmp)
            self.assertEqual(Path(path).name, "ai_news_2026-12-21.md")
            self.assertEqual(Path(path).read_text(encoding="utf-8"), render.render_report(data))
        self.assertEqual(config.ROOT, ROOT)
        self.assertTrue(str(config.DEFAULT_SOURCES).startswith(str(ROOT)))
        self.assertTrue(str(config.DEFAULT_OUTPUT_DIR).startswith(str(ROOT)))

    def test_run_without_saving(self):
        with tempfile.TemporaryDirectory() as tmp:
            src_file = Path(tmp) / "sources.json"
            src_file.write_text(json.dumps(self._cfg(), ensure_ascii=False), encoding="utf-8")
            data = pipeline.run(now=NOW, sources_path=src_file, output_dir=tmp,
                                fetcher=self._fetcher, save=False)
            self.assertIsNone(data["output_path"])
            self.assertEqual(len(list(Path(tmp).glob("ai_news_*.md"))), 0)
            data2 = pipeline.run(now=NOW, sources_path=src_file, output_dir=tmp,
                                 fetcher=self._fetcher)
            self.assertEqual(Path(data2["output_path"]).name, "ai_news_2026-12-21.md")
            self.assertTrue(Path(data2["output_path"]).exists())


class TestCLIAndConfig(unittest.TestCase):
    def test_parse_now_arg(self):
        self.assertEqual(parse_now_arg("2026-12-21T21:00:00+08:00", "Asia/Shanghai"), NOW)
        self.assertEqual(parse_now_arg("2026-12-21 21:00", "Asia/Shanghai"), NOW)
        self.assertEqual(parse_now_arg("2026-12-21T13:00:00Z", "Asia/Shanghai"), NOW)
        self.assertEqual(
            parse_now_arg("2026-12-21", "Asia/Shanghai"),
            datetime(2026, 12, 21, 15, 59, 59, tzinfo=UTC),
        )
        with self.assertRaises(ValueError):
            parse_now_arg("yesterday", "Asia/Shanghai")

    def test_get_tz_invalid(self):
        with self.assertRaises(ValueError):
            config.get_tz("Mars/Olympus")

    def test_load_bundled_sources(self):
        data = config.load_sources()
        self.assertIn("sources", data)
        self.assertGreaterEqual(len(data["sources"]), 5)
        ids = [s["id"] for s in data["sources"]]
        self.assertEqual(len(ids), len(set(ids)))
        for s in data["sources"]:
            self.assertTrue(s["url"].startswith(("http://", "https://")))
            self.assertIsInstance(s["name"], str)
            self.assertIsInstance(s.get("weight"), int)
        self.assertIsInstance(data["window_hours"], int)
        self.assertGreater(data["window_hours"], 0)

    def test_load_sources_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "s.json"

            p.write_text("{not json", encoding="utf-8")
            with self.assertRaises(ValueError):
                config.load_sources(p)

            p.write_text(json.dumps({"sources": [{"id": "x", "name": "X"}]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                config.load_sources(p)

            p.write_text(json.dumps({"sources": [
                {"id": "x", "name": "X", "url": "ftp://x"},
            ]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                config.load_sources(p)

            p.write_text(json.dumps({"sources": [
                {"id": "x", "name": "X", "url": "https://x"},
                {"id": "x", "name": "Y", "url": "https://y"},
            ]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                config.load_sources(p)

            p.write_text(json.dumps({"sources": [
                {"id": "x", "name": "X", "url": "https://x"},
            ]}), encoding="utf-8")
            data = config.load_sources(p)
            self.assertEqual(data["timezone"], config.DEFAULT_TZ)
            self.assertEqual(data["window_hours"], config.DEFAULT_WINDOW_HOURS)


class TestSelfContainedAndSkill(unittest.TestCase):
    ALLOWED_TOP = {
        "__future__", "argparse", "concurrent", "datetime", "email", "html",
        "json", "pathlib", "re", "sys", "typing", "urllib", "xml", "zoneinfo",
        "requests",
    }

    def test_package_imports_only_stdlib_requests_and_self(self):
        for py in (ROOT / "ai_news_24h").glob("*.py"):
            tree = ast.parse(py.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertIn(top, self.ALLOWED_TOP, f"{py.name} imports {top}")
                elif isinstance(node, ast.ImportFrom):
                    if node.level and node.level > 0:
                        continue  # 包内相对导入
                    top = (node.module or "").split(".")[0]
                    self.assertIn(top, self.ALLOWED_TOP | {"ai_news_24h"}, f"{py.name} imports {top}")

    def test_no_references_to_external_directories(self):
        forbidden = ("week10", "week11", "hub-zixin-udp", "/Users/", "skills/registry", "harness")
        files = list((ROOT / "ai_news_24h").glob("*.py")) + [ROOT / "sources.json", ROOT / "SKILL.md"]
        for f in files:
            text = f.read_text(encoding="utf-8")
            for word in forbidden:
                self.assertNotIn(word, text, f"{f.name} references external path/name: {word}")

    def test_skill_md_follows_repo_convention(self):
        skill = ROOT / "SKILL.md"
        self.assertTrue(skill.exists(), "homework/SKILL.md 不存在")
        text = skill.read_text(encoding="utf-8")
        self.assertTrue(text.startswith("---\n"))
        front = text.split("---", 2)[1]
        meta = {}
        for line in front.strip().splitlines():
            k, _, v = line.partition(":")
            meta[k.strip()] = v.strip()
        for key in ("name", "description", "when_to_use", "triggers", "version"):
            self.assertTrue(meta.get(key), f"frontmatter 缺少 {key}")
        self.assertRegex(meta["name"], r"^[a-z][a-z0-9_]{2,40}$")
        for section in ("## 步骤", "## 输出格式", "## 自检", "## 常见坑"):
            self.assertIn(section, text)
        self.assertIn("python -m ai_news_24h", text)

    def test_required_files_present(self):
        for rel in ("README.md", "requirements.txt", "sources.json", "outputs"):
            self.assertTrue((ROOT / rel).exists(), f"缺少 {rel}")


if __name__ == "__main__":
    unittest.main()
