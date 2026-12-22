"""
抓取网页正文工具。

搜索结果只给摘要，回答细节问题（数字、时间、表格）必须进正文。
所以这个工具是搜索的「下一跳」：拿到 URL → 取网页 → 净化正文 → 截断返回。

它刻意只做一件事：把网页变成「可读文本」。
不做 JS 渲染（那需要浏览器），不做反爬对抗——遇到取不到的页面就如实报错，
让模型知道「这个来源打不开」，而不是拿一段空白去猜。
"""

from __future__ import annotations

from urllib.parse import urlparse

from . import net
from .html_text import extract_title, html_to_text

MAX_CHARS_DEFAULT = 4000
_HARD_LIMIT = 20000


def fetch_page(url: str, max_chars: int = MAX_CHARS_DEFAULT) -> dict:
    """
    抓取一个 URL 的正文并转成纯文本。

    url       完整地址，必须带 http/https。
    max_chars 返回正文的最大字符数，默认 4000。过长会截断，需要更多就调大。
    """
    u = (url or "").strip()
    if not u:
        return {"ok": False, "error_type": "bad_args", "latency_ms": 0, "data": None,
                "content": "url 不能为空。"}

    parsed = urlparse(u)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return {"ok": False, "error_type": "bad_args", "latency_ms": 0, "data": None,
                "content": f"URL 不合法：{u}（必须是 http/https 开头且带域名）。"}

    max_chars = max(500, min(int(max_chars or MAX_CHARS_DEFAULT), _HARD_LIMIT))

    res = net.get(u, timeout=12, retries=1)
    if not res.ok:
        return {"ok": False, "error_type": res.error_type, "latency_ms": res.latency_ms, "data": None,
                "content": f"抓取失败：{res.error}（{u}）。如果这个来源打不开，"
                           f"可以换搜索结果里的其他链接，或如实说明该来源不可用。"}

    html = res.text or ""
    title = extract_title(html) or parsed.netloc
    text = html_to_text(html)

    if not text:
        return {"ok": True, "error_type": "empty", "latency_ms": res.latency_ms,
                "data": {"url": u, "title": title},
                "content": f"页面「{title}」取到了 HTML，但净化后没有正文"
                           f"（可能是纯 JS 渲染页或附件页）：{u}。这份来源无法引用。"}

    truncated = len(text) > max_chars
    body = text[:max_chars]

    head = f"页面正文（{title}）\n来源：{u}\n正文长度：{len(text)} 字" + \
           (f"，已截断到前 {max_chars} 字" if truncated else "")
    return {"ok": True, "error_type": None, "latency_ms": res.latency_ms,
            "content": head + "\n\n" + body,
            "data": {"url": u, "title": title, "chars": len(text), "truncated": truncated}}
