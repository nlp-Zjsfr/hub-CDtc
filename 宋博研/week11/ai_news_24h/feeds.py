"""RSS / Atom 抓取与解析：只负责「把源变成条目」，不做时间过滤和分类。"""

from __future__ import annotations

import html
import re
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import requests

from .config import DEFAULT_TIMEOUT, USER_AGENT

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")
_XML_ENC_RE = re.compile(rb"""^\s*<\?xml[^>]*encoding=["']([A-Za-z0-9._-]+)["']""")
_HEADERS = {
    "User-Agent": USER_AGENT,
    "Accept": "application/rss+xml, application/atom+xml, application/xml, text/xml, */*",
}
SUMMARY_MAX_CHARS = 180


def strip_html(text: str) -> str:
    """去 HTML 标签、反转义实体、压缩空白。"""
    if not text:
        return ""
    text = html.unescape(_TAG_RE.sub(" ", text))
    return _WS_RE.sub(" ", text).strip()


def parse_datetime(value: str | None) -> datetime | None:
    """把 RSS/Atom 的时间字符串转成带时区的 UTC datetime；解析不了返回 None。"""
    s = (value or "").strip()
    if not s:
        return None

    dt = None
    try:
        dt = parsedate_to_datetime(s)  # RFC 2822：Mon, 21 Dec 2026 08:30:00 +0000
    except (TypeError, ValueError, IndexError, OverflowError):
        dt = None
    if dt is None:
        iso = s[:-1] + "+00:00" if s.endswith(("Z", "z")) else s
        try:
            dt = datetime.fromisoformat(iso)  # ISO 8601：2026-12-21T09:15:00+08:00
        except ValueError:
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)  # 没带时区的时间按 UTC 处理
    return dt.astimezone(timezone.utc)


def _local(tag: str) -> str:
    """去掉 XML 命名空间：'{http://...}entry' → 'entry'。"""
    return tag.rsplit("}", 1)[-1]


def _children(el: ET.Element, name: str) -> list[ET.Element]:
    return [c for c in list(el) if _local(c.tag) == name]


def _first(el: ET.Element, *names: str) -> str:
    """按顺序找第一个非空子元素的文本。"""
    for name in names:
        for c in _children(el, name):
            t = (c.text or "").strip()
            if t:
                return t
    return ""


def _link(el: ET.Element) -> str:
    """取条目链接：RSS 是 <link>文本</link>，Atom 是 <link rel="alternate" href="..."/>。"""
    fallback = ""
    for c in _children(el, "link"):
        href = (c.attrib.get("href") or "").strip()
        if href:
            rel = (c.attrib.get("rel") or "alternate").strip().lower()
            if rel == "alternate":
                return href
            fallback = fallback or href
        elif (c.text or "").strip():
            return c.text.strip()
    if fallback:
        return fallback
    guid = _first(el, "guid", "id")
    if guid.startswith(("http://", "https://")):
        return guid
    return ""


def _truncate(text: str, max_chars: int = SUMMARY_MAX_CHARS) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1].rstrip() + "…"


def _parse_item(el: ET.Element, source: dict) -> dict | None:
    title = _first(el, "title")
    link = _link(el)
    if not title or not link:
        return None
    raw_desc = _first(el, "description", "summary", "content", "encoded")
    raw_date = _first(el, "pubDate", "published", "updated", "date")
    return {
        "title": strip_html(title),
        "url": link,
        "summary": _truncate(strip_html(raw_desc)),
        "published": parse_datetime(raw_date),
        "published_raw": raw_date,
        "source_id": source.get("id", ""),
        "source": source.get("name", source.get("id", "")),
        "kind": source.get("kind", "media"),
        "weight": int(source.get("weight", 0)),
        "language": source.get("language", ""),
    }


def parse_feed_with_stats(xml_text: str, source: dict) -> tuple[list[dict], int]:
    """解析 RSS 2.0 / Atom / RDF 文本，返回 (有效条目列表, 因缺标题或链接跳过的条数)。"""
    root = ET.fromstring(xml_text)
    root_name = _local(root.tag)
    if root_name == "rss":
        channel = next((c for c in list(root) if _local(c.tag) == "channel"), None)
        nodes = _children(channel, "item") if channel is not None else []
    elif root_name == "feed":
        nodes = _children(root, "entry")
    elif root_name == "RDF":
        nodes = _children(root, "item")
        if not nodes:
            channel = next((c for c in list(root) if _local(c.tag) == "channel"), None)
            nodes = _children(channel, "item") if channel is not None else []
    else:
        raise ValueError(f"不支持的 feed 格式：根元素 <{root_name}>")

    items: list[dict] = []
    skipped = 0
    for el in nodes:
        item = _parse_item(el, source)
        if item is None:
            skipped += 1
        else:
            items.append(item)
    return items, skipped


def parse_feed(xml_text: str, source: dict) -> list[dict]:
    """parse_feed_with_stats 的简化版：只返回有效条目。"""
    return parse_feed_with_stats(xml_text, source)[0]


def _decode_body(resp: requests.Response) -> str:
    """按 XML 声明 > HTTP 头 > utf-8 的顺序解码，避免 text/xml 被当成 latin-1。"""
    raw = resp.content
    enc = None
    m = _XML_ENC_RE.match(raw[:200])
    if m:
        enc = m.group(1).decode("ascii", "ignore")
    if not enc:
        ct = resp.headers.get("Content-Type", "")
        cm = re.search(r"charset=([A-Za-z0-9._-]+)", ct, re.I)
        if cm:
            enc = cm.group(1)
    enc = (enc or "utf-8").lower()
    if enc in ("iso-8859-1", "latin-1"):
        enc = "utf-8"  # Feed 极少真是 latin-1，按 utf-8 更稳
    try:
        return raw.decode(enc, errors="replace")
    except LookupError:
        return raw.decode("utf-8", errors="replace")


def fetch_feed(url: str, timeout: float = DEFAULT_TIMEOUT) -> str:
    """抓取 feed 原文。网络/HTTP 错误直接抛异常，由 pipeline 记录为该源失败。"""
    resp = requests.get(url, headers=_HEADERS, timeout=timeout)
    resp.raise_for_status()
    return _decode_body(resp)
