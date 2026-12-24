"""
收集最近 N 小时的 AI 新闻候选（只收集、不挑选、不写日报）。

分工：
  脚本做「确定的事」：抓源、解析、按时间过滤、按主题过滤、去重、落盘。
  Agent 做「要判断的事」：哪几条算大新闻、怎么归类、一句话怎么写。
  这样同一份候选可以反复挑，挑错了也能回头看当时有哪些候选。

只用标准库（urllib / xml / json），不需要 pip install。

用法：
  python collect_news.py                      # 最近 24 小时，输出到 ./outputs/<日期>/
  python collect_news.py --hours 48 --out D:/tmp/news
  python collect_news.py --offline sample_dir # 不联网，用本地保存的源文件（自检用）
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

USER_AGENT = "Mozilla/5.0 (compatible; ai-daily-news/1.0)"
TIMEOUT_SECONDS = 15

# 综合类媒体什么都发，要用关键词筛出 AI 相关的；AI 专门源不用筛。
AI_KEYWORDS = [
    "AI", "人工智能", "大模型", "智能体", "Agent", "LLM", "GPT", "OpenAI", "Anthropic",
    "Claude", "Gemini", "DeepSeek", "通义", "千问", "文心", "豆包", "Kimi", "智谱", "混元", "Llama",
    "Mistral", "具身", "自动驾驶", "算力", "英伟达", "Nvidia", "多模态", "生成式", "AIGC",
    "Copilot", "Sora", "Hugging Face", "开源模型",
]
# 第一版还有「模型、机器人、芯片、推理、训练、GPU」，实跑发现它们会放进扫地机器人、
# 手机发布、显示器促销这类条目，所以删掉了：宁可漏一条边缘新闻，也不让候选里全是噪音。


class NewsItem:
    """一条候选新闻。"""

    def __init__(self, title: str, url: str, source: str, published: datetime, summary: str = ""):
        self.title = title
        self.url = url
        self.source = source
        self.published = published          # 一律带时区（UTC）
        self.summary = summary

    def to_dict(self) -> dict:
        return {
            "title": self.title,
            "url": self.url,
            "source": self.source,
            "published_utc": self.published.strftime("%Y-%m-%d %H:%M"),
            "summary": self.summary,
        }


class FeedSource:
    """一个新闻源的配置。kind: rss（RSS 或 Atom 都行）| hn（Hacker News 搜索接口）。"""

    def __init__(self, name: str, url: str, kind: str = "rss", need_keyword: bool = False,
                 lang: str = "zh"):
        self.name = name
        self.url = url
        self.kind = kind
        self.need_keyword = need_keyword    # True = 综合源，要按 AI 关键词再筛一遍
        self.lang = lang


def default_sources() -> list[FeedSource]:
    """默认的源清单。增删源只改这里，同时更新 references/sources.md 里的说明。"""
    sources: list[FeedSource] = []
    # —— 一手源：公司自己的发布 ——
    sources.append(FeedSource("OpenAI News", "https://openai.com/news/rss.xml", lang="en"))
    sources.append(FeedSource("Hugging Face Blog", "https://huggingface.co/blog/feed.xml", lang="en"))
    # —— 英文媒体的 AI 频道 ——
    sources.append(FeedSource("TechCrunch AI",
                              "https://techcrunch.com/category/artificial-intelligence/feed/", lang="en"))
    sources.append(FeedSource("The Verge AI",
                              "https://www.theverge.com/rss/ai-artificial-intelligence/index.xml", lang="en"))
    # —— 中文媒体 ——
    sources.append(FeedSource("量子位", "https://www.qbitai.com/feed"))
    sources.append(FeedSource("IT之家", "https://www.ithome.com/rss/", need_keyword=True))
    sources.append(FeedSource("36氪", "https://www.36kr.com/feed", need_keyword=True))
    # —— 社区热度：Hacker News 上 100 分以上的帖子。接口的 query=AI 是模糊匹配
    #    （会搜到 Air Force），所以标题还要再过一遍关键词 ——
    sources.append(FeedSource("Hacker News", "https://hn.algolia.com/api/v1/search_by_date",
                              kind="hn", need_keyword=True, lang="en"))
    return sources


class FeedFetcher:
    """只负责「把一个网址的内容拿回来」。失败返回空串和原因，不抛异常。"""

    def fetch(self, url: str) -> tuple[str, str]:
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
                raw = response.read()
        except urllib.error.HTTPError as e:
            return "", f"HTTP {e.code}"
        except Exception as e:                      # 超时、DNS、证书……都算这个源本次不可用
            return "", type(e).__name__
        return raw.decode("utf-8", errors="replace"), ""


class OfflineFetcher:
    """自检用：从本地目录读事先保存的源文件，文件名 = 源的名字。"""

    def __init__(self, folder: Path):
        self.folder = folder

    def fetch_by_name(self, name: str) -> tuple[str, str]:
        for suffix in (".xml", ".json"):
            path = self.folder / (name + suffix)
            if path.exists():
                return path.read_text(encoding="utf-8"), ""
        return "", "本地没有这个源的样本"


class FeedParser:
    """把 RSS / Atom / HN JSON 解析成 NewsItem 列表。"""

    @staticmethod
    def _local(tag: str) -> str:
        """去掉 XML 命名空间：'{http://www.w3.org/2005/Atom}entry' → 'entry'。"""
        position = tag.rfind("}")
        return tag[position + 1:] if position >= 0 else tag

    @staticmethod
    def _clean(text: str, limit: int = 200) -> str:
        """去 HTML 标签、压空白、截断。"""
        text = re.sub(r"<[^>]+>", " ", text or "")
        text = text.replace("&nbsp;", " ").replace("&amp;", "&")
        text = re.sub(r"\s+", " ", text).strip()
        return text[:limit]

    @staticmethod
    def parse_time(text: str) -> datetime | None:
        """RSS 用 RFC822（Wed, 24 Dec 2026 08:00:00 GMT），Atom 用 ISO（2026-12-24T08:00:00Z）。
        解析不了返回 None；没写时区的按 UTC 处理（宁可偏几个小时，也不要整条丢掉）。"""
        text = (text or "").strip()
        if not text:
            return None
        parsed = None
        try:
            parsed = parsedate_to_datetime(text)
        except (TypeError, ValueError):
            parsed = None
        if parsed is None:
            # 36氪写的是「2026-12-24 18:22:58  +0800」：中间两个空格、时区没有冒号。
            # 先整理成标准 ISO 形状「2026-12-24T18:22:58+08:00」再解析。
            iso = re.sub(r"\s+", " ", text.replace("Z", "+00:00"))
            match = re.match(r"^(\d{4}-\d{2}-\d{2})[ T](\d{2}:\d{2}(?::\d{2})?)(?:\.\d+)? ?([+-]\d{2}):?(\d{2})?$", iso)
            if match:
                iso = f"{match.group(1)}T{match.group(2)}{match.group(3)}:{match.group(4) or '00'}"
            try:
                parsed = datetime.fromisoformat(iso)
            except ValueError:
                return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)

    def parse_rss(self, text: str, source: FeedSource) -> list[NewsItem]:
        items: list[NewsItem] = []
        try:
            root = ET.fromstring(text.encode("utf-8"))
        except ET.ParseError:
            return items
        for node in root.iter():
            if self._local(node.tag) not in ("item", "entry"):
                continue
            title, link, when, summary = "", "", "", ""
            for child in node:
                name = self._local(child.tag)
                value = (child.text or "").strip()
                if name == "title":
                    title = value
                elif name == "link":
                    # RSS：<link>网址</link>；Atom：<link href="网址"/>
                    if value:
                        link = value
                    elif not link or child.get("rel", "alternate") == "alternate":
                        link = child.get("href", link)
                elif name in ("pubDate", "published", "updated", "date"):
                    if not when or name in ("pubDate", "published"):
                        when = value
                elif name in ("description", "summary") and not summary:
                    summary = value
            published = self.parse_time(when)
            if not title or not link or published is None:
                continue
            items.append(NewsItem(self._clean(title, 120), link, source.name, published,
                                  self._clean(summary)))
        return items

    def parse_hn(self, text: str, source: FeedSource) -> list[NewsItem]:
        items: list[NewsItem] = []
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return items
        for hit in data.get("hits", []):
            title = (hit.get("title") or "").strip()
            if not title:
                continue
            url = hit.get("url") or ("https://news.ycombinator.com/item?id=" + str(hit.get("objectID")))
            published = datetime.fromtimestamp(int(hit.get("created_at_i", 0)), tz=timezone.utc)
            summary = f"HN {hit.get('points', 0)} 分 / {hit.get('num_comments', 0)} 评论"
            items.append(NewsItem(title, url, source.name, published, summary))
        return items


class TopicFilter:
    """综合源的 AI 关键词过滤。英文短词要按整词匹配，否则 "AI" 会命中 "said"、"tRAIn"。"""

    def __init__(self, keywords: list[str]):
        self.keywords = keywords

    def is_ai(self, item: NewsItem) -> bool:
        # 只看标题、不看摘要：综合源的摘要很长，正文里顺口提一句「AI」的手机、
        # 家电新闻都会被放进来（第一版就是这样，54 条候选里十来条不相关）。
        text = item.title
        for keyword in self.keywords:
            if keyword.isascii():
                if re.search(r"(?<![A-Za-z])" + re.escape(keyword) + r"(?![A-Za-z])", text, re.I):
                    return True
            elif keyword in text:
                return True
        return False


class Deduper:
    """去重：先按网址，再按标题相似度（字符二元组的 Jaccard）。

    只能去掉「同语言、标题接近」的重复；中英文报道同一件事它认不出来，
    那一步留给 Agent 在挑选时合并（SKILL.md 第 3 步）。
    """

    def __init__(self, threshold: float = 0.6):
        self.threshold = threshold

    @staticmethod
    def _bigrams(title: str) -> set[str]:
        text = re.sub(r"[^0-9a-z\u4e00-\u9fff]", "", title.lower())
        result: set[str] = set()
        for i in range(len(text) - 1):
            result.add(text[i:i + 2])
        return result

    def similarity(self, a: str, b: str) -> float:
        set_a, set_b = self._bigrams(a), self._bigrams(b)
        if not set_a or not set_b:
            return 0.0
        return len(set_a & set_b) / len(set_a | set_b)

    def dedupe(self, items: list[NewsItem]) -> list[NewsItem]:
        kept: list[NewsItem] = []
        seen_urls: set[str] = set()
        for item in items:
            url_key = item.url.split("?")[0].rstrip("/")
            if url_key in seen_urls:
                continue
            duplicate = False
            for other in kept:
                if self.similarity(item.title, other.title) >= self.threshold:
                    duplicate = True
                    break
            if duplicate:
                continue
            seen_urls.add(url_key)
            kept.append(item)
        return kept


class NewsCollector:
    """把上面几个类串起来：抓 → 解析 → 时间过滤 → 主题过滤 → 去重。"""

    def __init__(self, sources: list[FeedSource], hours: int = 24, now: datetime | None = None,
                 offline: OfflineFetcher | None = None):
        self.sources = sources
        self.hours = hours
        self.now = now or datetime.now(timezone.utc)
        self.fetcher = FeedFetcher()
        self.offline = offline
        self.parser = FeedParser()
        self.topic_filter = TopicFilter(AI_KEYWORDS)
        self.deduper = Deduper()
        self.report: list[dict] = []        # 每个源抓了多少、留了多少、失败原因

    def _hn_url(self, base: str) -> str:
        since = int((self.now - timedelta(hours=self.hours)).timestamp())
        query = urllib.parse.urlencode({
            "query": "AI", "tags": "story", "hitsPerPage": 30,
            "numericFilters": f"created_at_i>{since},points>100",
        })
        return base + "?" + query

    def collect(self) -> list[NewsItem]:
        earliest = self.now - timedelta(hours=self.hours)
        collected: list[NewsItem] = []
        for source in self.sources:
            if self.offline is not None:
                text, error = self.offline.fetch_by_name(source.name)
            else:
                url = self._hn_url(source.url) if source.kind == "hn" else source.url
                text, error = self.fetcher.fetch(url)
            if error:
                self.report.append({"source": source.name, "ok": False, "error": error,
                                    "parsed": 0, "in_window": 0, "kept": 0})
                continue
            if source.kind == "hn":
                parsed = self.parser.parse_hn(text, source)
            else:
                parsed = self.parser.parse_rss(text, source)
            in_window: list[NewsItem] = []
            for item in parsed:
                # 未来时间也丢掉：有的源时区写错，会出现「明天发布」的条目
                if earliest <= item.published <= self.now + timedelta(minutes=10):
                    in_window.append(item)
            kept: list[NewsItem] = []
            for item in in_window:
                if source.need_keyword and not self.topic_filter.is_ai(item):
                    continue
                kept.append(item)
            self.report.append({"source": source.name, "ok": True, "error": "",
                                "parsed": len(parsed), "in_window": len(in_window), "kept": len(kept)})
            collected.extend(kept)
        collected.sort(key=lambda item: item.published, reverse=True)
        return self.deduper.dedupe(collected)


class CandidateWriter:
    """落盘：一份 JSON（给程序）、一份 Markdown（给 Agent 和人读）。"""

    def write(self, folder: Path, items: list[NewsItem], report: list[dict], hours: int,
              now: datetime) -> tuple[Path, Path]:
        folder.mkdir(parents=True, exist_ok=True)
        json_path = folder / "candidates.json"
        md_path = folder / "candidates.md"
        payload = {
            "generated_utc": now.strftime("%Y-%m-%d %H:%M"),
            "hours": hours,
            "sources": report,
            "items": [item.to_dict() for item in items],
        }
        json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

        lines: list[str] = []
        lines.append(f"# AI 新闻候选（最近 {hours} 小时，共 {len(items)} 条）")
        lines.append("")
        lines.append(f"生成时间（UTC）：{payload['generated_utc']}")
        lines.append("")
        lines.append("| 源 | 状态 | 解析 | 时间窗内 | 留下 |")
        lines.append("|---|---|---|---|---|")
        for row in report:
            status = "正常" if row["ok"] else "失败：" + row["error"]
            lines.append(f"| {row['source']} | {status} | {row['parsed']} | {row['in_window']} | {row['kept']} |")
        lines.append("")
        for index in range(len(items)):
            item = items[index]
            lines.append(f"{index + 1}. [{item.source}] {item.title}")
            lines.append(f"   - 时间（UTC）：{item.published.strftime('%m-%d %H:%M')}")
            lines.append(f"   - 链接：{item.url}")
            if item.summary:
                lines.append(f"   - 摘要：{item.summary}")
        md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return json_path, md_path


def main() -> int:
    arg_parser = argparse.ArgumentParser(description="收集最近 N 小时的 AI 新闻候选")
    arg_parser.add_argument("--hours", type=int, default=24)
    arg_parser.add_argument("--out", default="", help="输出目录，默认 ./outputs/<今天日期>")
    arg_parser.add_argument("--offline", default="", help="不联网，从这个目录读源文件")
    args = arg_parser.parse_args()

    now = datetime.now(timezone.utc)
    offline = OfflineFetcher(Path(args.offline)) if args.offline else None
    collector = NewsCollector(default_sources(), hours=args.hours, now=now, offline=offline)
    items = collector.collect()

    folder = Path(args.out) if args.out else Path("outputs") / datetime.now().strftime("%Y-%m-%d")
    json_path, md_path = CandidateWriter().write(folder, items, collector.report, args.hours, now)

    ok_count = 0
    for row in collector.report:
        if row["ok"]:
            ok_count += 1
    print(f"源：{ok_count}/{len(collector.report)} 个可用；候选 {len(items)} 条")
    for row in collector.report:
        if not row["ok"]:
            print(f"  不可用：{row['source']}（{row['error']}）")
    print(f"候选清单：{md_path}")
    print(f"候选数据：{json_path}")
    # 可用的源不到一半，候选清单不可信：用非 0 退出码告诉 Agent「别拿这份直接写日报」
    return 0 if ok_count * 2 >= len(collector.report) else 2


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")     # Windows 控制台默认 GBK，中文会乱码
    raise SystemExit(main())
