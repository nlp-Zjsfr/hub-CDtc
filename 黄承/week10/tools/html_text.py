"""
把一段 HTML 变成「可读正文」。

不引入 bs4/lxml：本项目的目标环境是干净的标准库 + requests，
用标准库 HTMLParser 手写一个「够用」的提取器，反而更可控、更少依赖。

做的事情很少，但每一条都有用：
  1. 先取 <title>，再把 <head> 整段扔掉（否则 meta/link 的文本会混进正文）；
  2. 跳过 script / style / noscript / svg / template（它们的「文本」不是给人看的）；
  3. 块级标签当作换行，行内标签直接忽略；
  4. 折叠空白、限制连续空行。

它不追求「完美正文抽取」（那是 Readability 的活），
只保证：给模型看的内容里没有脚本、没有满屏空白、段落不糊成一坨。
"""

from __future__ import annotations

import html as html_mod
import re
from html.parser import HTMLParser

_SKIP_TAGS = {"script", "style", "noscript", "template", "svg", "iframe"}
_BLOCK_TAGS = {
    "p", "div", "br", "li", "ul", "ol", "tr", "td", "th", "table",
    "h1", "h2", "h3", "h4", "h5", "h6", "section", "article",
    "header", "footer", "blockquote", "pre", "hr", "form",
}

_TITLE_RE = re.compile(r"<title[^>]*>(.*?)</title>", re.S | re.I)
_HEAD_RE = re.compile(r"<head\b.*?</head>", re.S | re.I)
_WS_RE = re.compile(r"[ \t\u00a0]+")
_MULTI_NL_RE = re.compile(r"\n{3,}")


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs) -> None:
        tag = tag.lower()
        if tag in _SKIP_TAGS:
            self._skip_depth += 1
        elif tag in _BLOCK_TAGS:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in _SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif tag in _BLOCK_TAGS:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and data:
            self._parts.append(data)

    def text(self) -> str:
        return "".join(self._parts)


def extract_title(html: str) -> str:
    m = _TITLE_RE.search(html or "")
    return _clean_inline(m.group(1)) if m else ""


def html_to_text(html: str) -> str:
    """HTML → 纯文本（保留大致段落结构）。"""
    if not html:
        return ""
    body = _HEAD_RE.sub(" ", html)
    parser = _TextExtractor()
    try:
        parser.feed(body)
    except Exception:  # noqa: BLE001 - HTMLParser 对畸形标签偶发抛错，降级为粗暴去标签
        return _clean_inline(re.sub(r"<[^>]+>", " ", body))

    text = html_mod.unescape(parser.text())
    lines = [_WS_RE.sub(" ", ln).strip() for ln in text.splitlines()]
    text = "\n".join(ln for ln in lines if ln)
    return _MULTI_NL_RE.sub("\n\n", text).strip()


def _clean_inline(s: str) -> str:
    return _WS_RE.sub(" ", html_mod.unescape(re.sub(r"<[^>]+>", "", s or ""))).strip()
