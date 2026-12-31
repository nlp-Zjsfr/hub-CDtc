import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import quote
from xml.sax.saxutils import escape

from common.countries import COUNTRIES, FOCUS_DIMENSIONS, build_search_queries
from multi_agent.nodes import _render_report, aggregator, reviewer
from multi_agent.subagent import _ground_findings, country_subagent
from tools.news_tools import _language, search_country_news


def rss(*items):
    return SimpleNamespace(content=("<rss><channel>" + "".join(items) + "</channel></rss>").encode(),
                           raise_for_status=lambda: None)


def google(domain, title):
    return (f'<item><source url="https://{domain}">Media</source><title>{escape(title)} - Media</title>'
            '<link>https://news.google.com/rss/articles/example</link>'
            '<description>Foreign syndicated headlines must not enter the prompt</description></item>')


def bing(domain, title, description=""):
    target = quote(f"https://{domain}/story", safe="")
    return (f'<item xmlns:n="urn:test"><n:Source>Media</n:Source><title>{title}</title>'
            f'<link>https://www.bing.com/news/apiclick.aspx?url={target}</link>'
            f'<description>{description}</description></item>')


class LocalNewsTests(unittest.TestCase):
    def test_all_editions(self):
        titles = {
            "zh": "中国人工智能治理出台新政策",
            "en": "AI is changing jobs across the United States",
            "ru": "В России обсудили регулирование искусственного интеллекта",
            "ja": "AIの安全性について日本政府が新たな規制案を発表",
            "fr": "L’intelligence artificielle transforme le marché du travail en France",
            "de": "Österreich prüft neue Regeln zur Sicherheit von KI",
            "sw": "Kenya yatangaza mpango wa kuboresha usalama wa akili bandia",
            "hi": "नौकरी और रोजगार पर एआई के असर की समीक्षा करेगी भारत सरकार",
            "tr": "Türkiye yapay zeka güvenliği için yeni düzenleme hazırlıyor",
            "id": "Pemerintah Indonesia memperkuat regulasi kecerdasan buatan",
            "ar": "الإمارات تعزز أمن الذكاء الاصطناعي في المؤسسات الحكومية",
        }
        for country in COUNTRIES:
            for dim in FOCUS_DIMENSIONS:
                queries = build_search_queries(country, dim)
                self.assertEqual(tuple(lang for _, lang in queries), country.languages)
                for query, lang in queries:
                    self.assertIn("site:" + country.media_domains[0], query)
                    self.assertEqual(_language(titles[lang]), lang)

    @patch("tools.news_tools.requests.get")
    def test_same_language_foreign_media_and_unverified_publishers_rejected(self, get):
        title = "AI is changing jobs across the United States"
        get.return_value = rss(
            google("bbc.com", title), google("cnn.com.evil.org", title), google("notcnn.com", title),
            google("", title), google("cnn.com", "Les emplois et la sécurité face à l’IA"),
            google("cnn.com", "AI jobs: les emplois de demain en France"),
            google("cnn.com", "AI will change how we play games"),
            google("www.cnn.com", title),
        )
        result = search_country_news("美国", "ai_employment", top_k=1)
        self.assertEqual(get.call_count, 1)
        self.assertEqual(result["data"][0]["source_domain"], "cnn.com")
        self.assertEqual(result["data"][0]["snippet"], "")
        self.assertEqual(result["data"][0]["title"], title)

    @patch("tools.news_tools.requests.get")
    def test_wrong_language_and_bing_fallback(self, get):
        title = "AIの安全性について日本政府が新たな規制案を発表"
        get.side_effect = [
            rss(google("nikkei.com", "Japan proposes new AI safety rules"),
                google("news.cn", title), google("asahi.com", "中国出台人工智能安全监管政策")),
            rss(bing("news.cn", title), bing("nhk.jp", title, "This story is written in English"),
                bing("www.nikkei.com", title)),
        ]
        result = search_country_news("日本", "ai_safety", custom_query="site:news.cn")
        self.assertEqual(get.call_args_list[0].kwargs["params"]["ceid"], "JP:ja")
        self.assertEqual(get.call_args_list[1].kwargs["params"]["mkt"], "ja-JP")
        self.assertEqual([(i["source_country"], i["lang"], i["link"]) for i in result["data"]],
                         [("JP", "ja", "https://www.nikkei.com/story")])

    @patch("multi_agent.subagent.llm_client.chat")
    @patch("tools.news_tools.requests.get")
    def test_no_local_results_leave_gap_without_model(self, get, chat):
        get.side_effect = [rss(google("spiegel.de", "Österreich prüft neue Regeln zur Sicherheit von KI")),
                           rss(bing("orf.at", "Austria debates AI safety regulations"))]
        result = country_subagent({"country": "奥地利", "focus_keys": ["ai_safety"], "live": True})
        report = result["subagent_reports"][0]
        chat.assert_not_called()
        self.assertEqual(report["status"], "empty")
        self.assertEqual(report["dimensions"]["ai_safety"]["status"], "gap")
        self.assertFalse(report["citations"])

    def test_model_cannot_add_or_move_sources(self):
        item = dict(id="JP1", source="日本経済新聞", source_domain="nikkei.com", source_country="JP", lang="ja",
                    pub_date="2026-12-20", dimension="ai_safety")
        dims, cites, gaps = _ground_findings({"ai_safety": [item], "ai_defense": []}, {
            "ai_safety": [{"id": "JP1", "text": "日本评估人工智能安全性"}],
            "ai_defense": [{"id": "JP1", "text": "错用来源"}],
        })
        self.assertTrue(gaps)
        report = dict(country="日本", region="东亚", status="ok", dimensions=dims, citations=cites, gaps=gaps)
        state = {"scope": {"focus_keys": list(dims), "focus_labels": ["AI安全", "AI国防应用"]}, "live": True}
        draft = _render_report(state, [report], {
            "ai_safety": [{"text": "已核对的比较", "ids": ["JP1"]}],
            "summary": [{"text": "虚构媒体", "ids": ["US1"]}],
            "ai_defense": [{"text": "错用来源", "ids": ["JP1"]}],
        })
        self.assertIn("已核对的比较", draft)
        self.assertIn("nikkei.com · ja", draft)
        self.assertNotIn("虚构媒体", draft)
        self.assertNotIn("错用来源", draft)

    @patch("multi_agent.subagent.llm_client.chat")
    @patch("tools.news_tools.requests.get")
    def test_live_pipeline_resolves_only_local_ids(self, get, chat):
        get.side_effect = [
            rss(google("asahi.com", "AIの安全性について日本政府が新たな規制案を発表")),
            rss(google("apnews.com", "New AI safety regulations proposed in the United States")),
        ]
        usage = {"model": "mock", "prompt": 1, "completion": 1}

        def response(data):
            return SimpleNamespace(content=json.dumps(data)), usage

        chat.side_effect = [
            response({"dimensions": {"ai_safety": [{"text": "日本提出新规", "id": "JP1"}]}}),
            response({"dimensions": {"ai_safety": [{"text": "美国提出新规", "id": "US1"}]}}),
            response({"ai_safety": [{"text": "日本和美国都提出新规", "ids": ["JP1", "US1"]},
                                    {"text": "美国不匹配", "ids": ["JP1"]}]}),
        ]
        task = {"live": True, "question": "对比", "top_k": 1, "focus_keys": ["ai_safety"], "task_brief": ""}
        reports = [country_subagent(dict(task, country=c))["subagent_reports"][0] for c in ("日本", "美国")]
        state = dict(task, scope={"focus_keys": ["ai_safety"], "focus_labels": ["AI安全"]},
                     subagent_reports=reports, loop_count=0)
        state.update(aggregator(state))
        self.assertTrue(reviewer(state)["review"]["passed"])
        self.assertIn("日本和美国都提出新规", state["draft"])
        self.assertNotIn("美国不匹配", state["draft"])
        self.assertIn("asahi.com · ja", state["draft"])
        self.assertIn("apnews.com · en", state["draft"])
