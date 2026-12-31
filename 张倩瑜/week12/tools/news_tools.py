"""
实时新闻检索工具（供各个派生国家 Subagent 独立调用）。

Google News 和 Bing 只负责发现候选。两路都要通过本国媒体域名和原文语种校验。

设计要点：
  - 每个 Subagent 只检索自己负责国家的新闻，使用统一工具返回结构 {ok, content, error_type, latency_ms, data}；
  - 内部通过轻量信号量限流，避免 12 个国家 Subagent 并行检索时触发限速；
  - 所有返回条目均保留真实媒体来源（source）、发布日期（pub_date）与原文链接（link），不编造任何新闻。
"""

from __future__ import annotations

import email.utils
import html
import re
import threading
import time
import xml.etree.ElementTree as ET
from urllib.parse import parse_qs, urlsplit

import requests
from lingua import Language, LanguageDetectorBuilder

from common.countries import (
    COUNTRY_BY_NAME,
    DIMENSION_BY_KEY,
    LOCAL_TERMS,
    CountryProfile,
    build_search_queries,
    match_country,
)
from tools.base import err, ok

_HTTP_SEM = threading.Semaphore(8)
_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/rss+xml, application/xml, text/xml;q=0.9, */*;q=0.8",
}
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
# 在同一检测器中让不同语种竞争，不能只加载目标语言；无法明确区分时舍弃。
_DETECTOR = LanguageDetectorBuilder.from_languages(
    Language.CHINESE, Language.JAPANESE, Language.RUSSIAN, Language.UKRAINIAN,
    Language.ENGLISH, Language.FRENCH, Language.GERMAN, Language.SWAHILI,
    Language.HINDI, Language.MARATHI, Language.TURKISH, Language.INDONESIAN,
    Language.MALAY, Language.ARABIC, Language.PERSIAN, Language.URDU,
    Language.SPANISH, Language.PORTUGUESE, Language.ITALIAN, Language.DUTCH,
).with_minimum_relative_distance(0.15).build()

SEARCH_NEWS_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "search_country_news",
        "description": "只检索该国媒体以当地语言发布的 AI 新闻，返回原文标题、媒体域名、语种、日期和链接。",
        "parameters": {
            "type": "object",
            "properties": {
                "country": {"type": "string", "description": "国家名称（如 中国、美国、阿联酋）"},
                "dimension": {
                    "type": "string",
                    "enum": ["ai_safety", "ai_defense", "ai_employment", "ai_infrastructure"],
                    "description": "关注维度键名",
                },
                "custom_query": {
                    "type": "string",
                    "description": "可选本地语言补充检索词，不改变媒体与语种限制",
                },
                "top_k": {
                    "type": "integer",
                    "description": "返回新闻条数，范围 1-8，默认 5",
                },
            },
            "required": ["country", "dimension"],
        },
    },
}


def _clean_html(raw: str | None) -> str:
    if not raw:
        return ""
    text = html.unescape(raw)
    text = _TAG_RE.sub(" ", text)
    text = _WS_RE.sub(" ", text).strip()
    return text[:220] + ("…" if len(text) > 220 else "")


def _parse_date(pub_raw: str | None) -> tuple[str, float]:
    """返回 (YYYY-MM-DD, unix_timestamp)。解析失败返回 ("日期未知", 0.0)。"""
    if not pub_raw:
        return "日期未知", 0.0
    try:
        dt = email.utils.parsedate_to_datetime(pub_raw.strip())
        return dt.strftime("%Y-%m-%d"), dt.timestamp()
    except Exception:
        m = re.search(r"(20\d{2}-\d{2}-\d{2})", pub_raw)
        if m:
            return m.group(1), 0.0
        return pub_raw.strip()[:16], 0.0


def _split_title_and_source(title: str, explicit_source: str) -> tuple[str, str]:
    """Google News RSS 标题常带 ' - 媒体名' 后缀，拆干净避免重复。"""
    clean_title = _WS_RE.sub(" ", html.unescape(title or "")).strip()
    source = _WS_RE.sub(" ", html.unescape(explicit_source or "")).strip()
    if " - " in clean_title:
        head, tail = clean_title.rsplit(" - ", 1)
        if not source and len(tail) <= 45:
            source = tail.strip()
            clean_title = head.strip()
        elif source and tail.strip().lower() == source.lower():
            clean_title = head.strip()
    return clean_title, source or "未知媒体"


def _host(url: str) -> str:
    try:
        part = urlsplit(url)
        if part.scheme in ("http", "https") and not part.username and "\\" not in part.netloc:
            return (part.hostname or "").rstrip(".")
    except ValueError:
        pass
    return ""


def _local_domain(url: str, country: CountryProfile) -> str:
    host = _host(url)
    return next((d for d in country.media_domains if host == d or host.endswith("." + d)), "")


def _language(text: str) -> str:
    if sum(ch.isalpha() for ch in text) < 5:
        return ""
    detected = _DETECTOR.detect_language_of(text)
    return detected.iso_code_639_1.name.lower() if detected else ""


def _matches(text: str, alternatives: str) -> bool:
    """RSS 命中有时只因网页其他位置含有关键词，要求新闻本身也有相关内容。"""
    for phrase in alternatives.lower().replace('"', '').split(" or "):
        if phrase in ("ai", "ia", "ki", "ии"):
            if re.search(rf"(?<![a-zа-я]){phrase}(?![a-zа-я])", text):
                return True
        elif phrase in text:
            return True
    return False


def _parse_item(node: ET.Element, country: CountryProfile, lang: str, engine: str) -> dict | None:
    link = (node.findtext("link") or "").strip()
    if engine == "google":
        # 聚合链接不代表媒体归属。Google 的 description 可能拼接多家媒体，不能当作单篇摘要。
        publisher = node.find("source")
        if publisher is None:
            return None
        domain = _local_domain(publisher.get("url", ""), country)
        if not link.startswith("https://news.google.com/rss/articles/") and _local_domain(link, country) != domain:
            return None
        source = publisher.text
        snippet = ""
    else:
        # Bing 的 News:Source 命名空间随查询变化，媒体域名取原文链接，不信任显示名。
        if _host(link) in ("www.bing.com", "bing.com"):
            link = parse_qs(urlsplit(link).query).get("url", [""])[0]
        domain = _local_domain(link, country)
        source = node.findtext("{*}Source")
        snippet = _clean_html(node.findtext("description"))

    if not domain or lang not in country.languages:
        return None
    title, source = _split_title_and_source(node.findtext("title") or "", source or domain)
    if _language(title) != lang:
        return None
    if snippet and _language(snippet) != lang:
        return None
    pub_date, ts = _parse_date(node.findtext("pubDate"))
    return {
        "title": title, "source": source, "source_domain": domain, "source_country": country.code,
        "pub_date": pub_date, "timestamp": ts, "link": link, "snippet": snippet,
        "lang": lang, "engine": f"{engine}_news_rss",
    }


def _fetch_rss(engine: str, country: CountryProfile, query: str, lang: str,
               dimension: str, timeout: float) -> list[dict]:
    locale = f"{lang}-{country.code}"
    if engine == "google":
        url = "https://news.google.com/rss/search"
        edition = "zh-Hans" if lang == "zh" else lang
        params = {"q": query, "hl": locale, "gl": country.code, "ceid": f"{country.code}:{edition}"}
    else:
        url = "https://www.bing.com/news/search"
        params = {"q": query, "format": "rss", "mkt": locale}
    with _HTTP_SEM:
        resp = requests.get(url, params=params, headers=_HEADERS, timeout=timeout)
    resp.raise_for_status()
    root = ET.fromstring(resp.content)
    terms = LOCAL_TERMS[lang]
    hits = []
    for node in root.findall(".//item"):
        item = _parse_item(node, country, lang, engine)
        if item:
            text = (item["title"] + " " + item["snippet"]).lower().replace("a.i.", "ai")
            if _matches(text, terms.ai) and _matches(text, getattr(terms, dimension)):
                hits.append(item)
    return hits


def _dedup_and_rank(items: list[dict], top_k: int) -> list[dict]:
    """按标题去重，优先最新日期排序，去掉内部排序用的 timestamp 字段。"""
    seen: set[str] = set()
    unique: list[dict] = []
    for it in sorted(items, key=lambda x: x.get("timestamp", 0.0), reverse=True):
        norm = re.sub(r"[\W_]+", "", it["title"].lower())[:60]
        if not norm or norm in seen:
            continue
        seen.add(norm)
        clean = {k: v for k, v in it.items() if k != "timestamp"}
        unique.append(clean)
        if len(unique) >= top_k:
            break
    return unique


def search_country_news(
    country: str,
    dimension: str,
    *,
    custom_query: str = "",
    top_k: int = 5,
    timeout: float = 10.0,
) -> dict:
    """
    检索某个国家在某个 AI 核心维度上的公开新闻。
    返回统一结构：{ok, content, error_type, latency_ms, data, country, dimension, queries}
    """
    t0 = time.perf_counter()
    top_k = max(1, min(8, int(top_k or 5)))

    canonical = match_country(country)
    if not canonical or canonical not in COUNTRY_BY_NAME:
        return err(
            f"不支持的国家：{country}",
            "invalid_country",
            t0,
            data=[],
            country=country,
            dimension=dimension,
        )
    if dimension not in DIMENSION_BY_KEY:
        return err(
            f"不支持的关注维度：{dimension}",
            "invalid_dimension",
            t0,
            data=[],
            country=canonical,
            dimension=dimension,
        )

    profile = COUNTRY_BY_NAME[canonical]
    dim = DIMENSION_BY_KEY[dimension]

    queries = build_search_queries(profile, dim, custom_query)

    collected: list[dict] = []
    errors: list[str] = []
    used_queries: list[str] = []

    for engine in ("google", "bing"):
        for q, lang in queries:
            used_queries.append(q)
            try:
                collected.extend(_fetch_rss(engine, profile, q, lang, dimension, timeout))
            except (requests.RequestException, ET.ParseError) as e:
                errors.append(f"{engine}({lang}): {type(e).__name__}")
        if len(_dedup_and_rank(collected, top_k)) >= top_k:
            break

    ranked = _dedup_and_rank(collected, top_k=top_k)
    for it in ranked:
        it["country"] = canonical
        it["dimension"] = dimension
        it["dimension_label"] = dim.label

    if not ranked and len(errors) == len(used_queries):
        return err(
            f"{canonical}「{dim.label}」检索失败：{'；'.join(errors[:2])}",
            "network_error",
            t0,
            data=[],
            country=canonical,
            dimension=dimension,
            dimension_label=dim.label,
            queries=used_queries,
        )

    if not ranked:
        return ok(
            f"{canonical}「{dim.label}」未找到符合本国媒体和当地语言要求的报道。",
            t0,
            data=[],
            country=canonical,
            dimension=dimension,
            dimension_label=dim.label,
            queries=used_queries,
        )

    lines = [
        f"- [{it['pub_date']} | {it['source']}] {it['title']}"
        for it in ranked
    ]
    return ok(
        f"{canonical}「{dim.label}」命中 {len(ranked)} 条新闻：\n" + "\n".join(lines),
        t0,
        data=ranked,
        country=canonical,
        dimension=dimension,
        dimension_label=dim.label,
        queries=used_queries,
    )
