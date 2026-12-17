# -*- coding: utf-8 -*-
"""联网搜索工具：web_search(query) 与 fetch_page(url)。
搜索后端：设了 TAVILY_API_KEY 就用 Tavily；否则用不需要 Key 的 DuckDuckGo 网页版。
黑名单：过滤不可信来源（SEARCH_BLOCK_DOMAINS 环境变量可追加，逗号分隔）。"""
import os
import re
import time
from html import unescape
from urllib.parse import parse_qs, unquote, urlparse

import requests

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36"}
BLOCK_DOMAINS = {"zhihu.com/zvideo"} | {d for d in os.getenv("SEARCH_BLOCK_DOMAINS", "").split(",") if d}


def _strip(s):
    return unescape(re.sub(r"<.*?>", "", s)).strip()


def _blocked(url):
    for d in BLOCK_DOMAINS:
        if d in url:
            return True
    return False


class TavilyBackend:
    name = "tavily"

    def search(self, query, limit):
        r = requests.post("https://api.tavily.com/search", timeout=20,
                          json={"api_key": os.environ["TAVILY_API_KEY"], "query": query, "max_results": limit})
        r.raise_for_status()
        rows = []
        for it in r.json().get("results", []):
            rows.append({"title": it["title"], "url": it["url"], "snippet": it.get("content", "")[:300]})
        return rows


class DuckDuckGoBackend:
    name = "duckduckgo"
    PATTERN = re.compile(r'class="result__a" href="([^"]+)">(.*?)</a>.*?class="result__snippet"[^>]*>(.*?)</a>', re.S)

    def search(self, query, limit):
        r = requests.post("https://html.duckduckgo.com/html/", data={"q": query}, headers=UA, timeout=20)
        r.raise_for_status()
        rows = []
        for href, title, snippet in self.PATTERN.findall(r.text):
            url = unquote(parse_qs(urlparse(href).query).get("uddg", [href])[0])
            rows.append({"title": _strip(title), "url": url, "snippet": _strip(snippet)[:300]})
        return rows


class BingBackend:
    name = "bing"
    PATTERN = re.compile(r'<li class="b_algo".*?<h2[^>]*><a[^>]*href="([^"]+)"[^>]*>(.*?)</a></h2>(.*?)</li>', re.S)

    def search(self, query, limit):
        r = requests.get("https://cn.bing.com/search", params={"q": query}, timeout=20,
                         headers={**UA, "Accept-Language": "zh-CN,zh;q=0.9"})
        r.raise_for_status()
        rows = []
        for href, title, rest in self.PATTERN.findall(r.text):
            paras = re.findall(r"<p[^>]*>(.*?)</p>", rest, re.S)
            rows.append({"title": _strip(title), "url": unescape(href), "snippet": _strip(paras[0])[:300] if paras else ""})
        return rows


def _backends():
    """按优先级排列：有 Key 用 Tavily；其余无需 Key，前一个失败/无结果就换下一个。"""
    chain = [BingBackend(), DuckDuckGoBackend()]
    return [TavilyBackend()] + chain if os.getenv("TAVILY_API_KEY") else chain


def _result(ok, content, error_type=None, started=0.0):
    return {"ok": ok, "content": content, "error_type": error_type, "latency_ms": int((time.perf_counter() - started) * 1000)}


def web_search(query, limit=6):
    started = time.perf_counter()
    query = str(query or "").strip()
    if not query:
        return _result(False, "【参数错误】query 不能为空。示例：web_search(query=\"DeepSeek 最新发布\")", "param_error", started)
    rows, backend, errors = [], None, []
    for candidate in _backends():
        try:
            found = [x for x in candidate.search(query, 20) if not _blocked(x["url"])]
        except Exception as e:
            errors.append(f"{candidate.name}:{type(e).__name__}")
            continue
        if found:
            rows, backend = found[: int(limit)], candidate
            break
        errors.append(f"{candidate.name}:无结果")
    if backend is None and errors and all(":无结果" not in e for e in errors):
        return _result(False, f"【搜索失败】所有后端都出错（{', '.join(errors)}）。这是接口问题，不代表没有结果；可换关键词重试一次，仍失败就如实告诉用户。", "exec_error", started)
    if not rows:
        return _result(True, f"【搜索无结果】没有找到与「{query}」相关的网页。可换关键词（更具体或换语言）再搜；不要凭记忆补答案。", None, started)
    lines = [f"【搜索结果】{query}（来源：{backend.name}，共 {len(rows)} 条，时间 {time.strftime('%Y-%m-%d %H:%M')}）"]
    for i, x in enumerate(rows, 1):
        lines.append(f"[{i}] {x['title']}\n    {x['url']}\n    {x['snippet']}")
    lines.append("注意：摘要可能不完整，关键数字/日期请用 fetch_page 打开原文核对；回答时注明来源 URL。")
    return _result(True, "\n".join(lines), None, started)


def fetch_page(url, max_chars=3000):
    started = time.perf_counter()
    url = str(url or "").strip()
    if not url.startswith(("http://", "https://")):
        return _result(False, "【参数错误】url 必须以 http:// 或 https:// 开头。", "param_error", started)
    try:
        r = requests.get(url, headers=UA, timeout=20)
        r.raise_for_status()
    except Exception as e:
        return _result(False, f"【网页读取失败】{type(e).__name__}。换一个搜索结果里的链接试试。", "exec_error", started)
    r.encoding = r.apparent_encoding or r.encoding
    text = re.sub(r"(?is)<(script|style|noscript).*?</\1>", " ", r.text)
    text = re.sub(r"\s+", " ", _strip(text))
    cut = text[: int(max_chars)]
    tail = f"（正文共 {len(text)} 字，只显示前 {len(cut)} 字）" if len(text) > len(cut) else ""
    return _result(True, f"【网页正文】{url}{tail}\n{cut}", None, started)


if __name__ == "__main__":
    import sys
    print(web_search(" ".join(sys.argv[1:]) or "今天的新闻")["content"])
