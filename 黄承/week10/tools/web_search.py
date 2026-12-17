"""
联网搜索工具：搜索引擎的「多引擎 + 降级」封装。

为什么不是「接一个搜索 API 就完事」：
  真实环境里搜索源是会变的——免费直连页会被限流、被墙、改版。
  所以这里把「引擎」做成可替换的插槽，按顺序尝试，谁先给出结果就用谁，
  并把「这次用的是哪个引擎」一并返回，出问题时能立刻定位。

引擎与优先级（engine="auto"）：
  1. tavily   —— 有 TAVILY_API_KEY 时优先：返回结构化 JSON，最稳
  2. bing     —— 直连 bing.com 搜索页，解析 <li class="b_algo">
  3. duckduckgo —— 直连 html.duckduckgo.com，国内多数网络不可达，作为兜底

返回值统一为 [{title, url, snippet}]，与具体引擎解耦：
上层（Agent / CLI / MCP）看到的永远是同一形状。
"""

from __future__ import annotations

import json
import os
import re
import time
from urllib.parse import parse_qs, unquote, urlparse

from . import net
from .html_text import _clean_inline

ENGINES = ("auto", "tavily", "bing", "duckduckgo")

_ACCEPT_LANG = {"Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8"}


# ---------------------------------------------------------------- 引擎实现

def _tavily(query: str, top_k: int) -> list[dict]:
    key = os.getenv("TAVILY_API_KEY", "").strip()
    if not key:
        return []
    res = net.post(
        "https://api.tavily.com/search",
        json_body={"api_key": key, "query": query, "max_results": top_k, "search_depth": "basic"},
        timeout=15,
    )
    if not res.ok:
        return []
    try:
        payload = json.loads(res.text)
    except json.JSONDecodeError:
        return []
    out = []
    for item in payload.get("results", [])[:top_k]:
        out.append({
            "title": (item.get("title") or "").strip(),
            "url": (item.get("url") or "").strip(),
            "snippet": re.sub(r"\s+", " ", (item.get("content") or "")).strip(),
        })
    return [x for x in out if x["url"]]


def _bing(query: str, top_k: int) -> list[dict]:
    res = net.get("https://www.bing.com/search",
                   params={"q": query, "setlang": "zh-hans"},
                   headers=_ACCEPT_LANG, timeout=10)
    if not res.ok:
        return []
    # 每条结果是一个 <li class="b_algo">；按它切块，再在块内取标题与摘要。
    blocks = re.split(r'<li class="b_algo"', res.text)[1:]
    out: list[dict] = []
    for block in blocks:
        head = re.search(r'<h2[^>]*>\s*<a[^>]*href="([^"]+)"[^>]*>(.*?)</a>', block, re.S)
        if not head:
            continue
        url = head.group(1)
        if url.startswith("/"):          # 站内相对链接，跳过
            continue
        title = _clean_inline(head.group(2))
        para = re.search(r"<p[^>]*>(.*?)</p>", block, re.S)
        snippet = _clean_inline(para.group(1))[:280] if para else ""
        out.append({"title": title or url, "url": url, "snippet": snippet})
        if len(out) >= top_k:
            break
    return out


def _duckduckgo(query: str, top_k: int) -> list[dict]:
    res = net.get("https://html.duckduckgo.com/html/", params={"q": query}, timeout=8)
    if not res.ok:
        return []
    out: list[dict] = []
    for m in re.finditer(r'<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
                         res.text, re.S):
        url = _unwrap_ddg(m.group(1))
        title = _clean_inline(m.group(2))
        if url:
            out.append({"title": title or url, "url": url, "snippet": ""})
        if len(out) >= top_k:
            break

    # 摘要与标题在 DOM 里是分开的，按出现顺序对齐即可。
    snippets = [_clean_inline(s) for s in
                re.findall(r'class="result__snippet"[^>]*>(.*?)</a>', res.text, re.S)]
    for i, snip in enumerate(snippets):
        if i < len(out):
            out[i]["snippet"] = snip[:280]
    return out


def _unwrap_ddg(href: str) -> str:
    """DDG 的结果链接会包一层 /l/?uddg=<真实地址>，剥掉这层再返回。"""
    if href.startswith("//"):
        href = "https:" + href
    if "uddg=" in href:
        try:
            return unquote(parse_qs(urlparse(href).query).get("uddg", [""])[0])
        except Exception:  # noqa: BLE001
            return href
    return href


_IMPL = {"tavily": _tavily, "bing": _bing, "duckduckgo": _duckduckgo}


def _engine_order(engine: str) -> list[str]:
    if engine != "auto":
        return [engine]
    order = ["bing", "duckduckgo"]           # 国内可达性排序
    if os.getenv("TAVILY_API_KEY", "").strip():
        order.insert(0, "tavily")
    return order


# ---------------------------------------------------------------- 对外接口

def web_search(query: str, top_k: int = 5, engine: str = "auto") -> dict:
    """
    联网搜索，返回若干条「标题 + 链接 + 摘要」。

    query  搜索词。用关键词组合，不要写成一整句自然语言。
    top_k  返回条数，默认 5，最多 10。
    engine 指定引擎（auto / tavily / bing / duckduckgo）。默认 auto 自动降级。
    """
    q = (query or "").strip()
    if not q:
        return {"ok": False, "error_type": "bad_args", "latency_ms": 0, "data": None,
                "content": "query 不能为空。"}

    top_k = max(1, min(int(top_k or 5), 10))
    engine = engine if engine in ENGINES else "auto"

    used, results, errors = "", [], []
    t0 = time.perf_counter()
    for name in _engine_order(engine):
        fn = _IMPL.get(name)
        if fn is None:
            continue
        try:
            hits = fn(q, top_k)
        except Exception as exc:  # noqa: BLE001 - 任何引擎异常都不该中断整体降级
            errors.append(f"{name}: {type(exc).__name__}")
            continue
        if hits:
            used, results = name, hits[:top_k]
            break
        errors.append(f"{name}: 无结果")

    # 掐表放在整段降级之外：多引擎依次尝试的总耗时才算这次搜索的真实延迟，
    # 否则前端看到的是「搜了十几秒，却显示 0 ms」。
    latency = int((time.perf_counter() - t0) * 1000)

    if not results:
        # 「所有引擎都没结果」与「引擎全挂了」要分开措辞，
        # 否则模型会把「接口打不开」当成「这个问题不存在」。
        detail = "，".join(errors) or "无可用引擎"
        return {"ok": False, "error_type": "empty", "latency_ms": latency, "data": None,
                "content": f"搜索「{q}」没有返回结果（{detail}）。"
                           f"可以换更具体的关键词，或直接如实告知用户查不到。"}

    lines = [f"搜索「{q}」（引擎 {used}，共 {len(results)} 条）："]
    for i, r in enumerate(results, 1):
        lines.append(f"[{i}] {r['title']}\n    {r['url']}")
        if r["snippet"]:
            lines.append(f"    {r['snippet']}")
    lines.append("摘要往往不完整；需要正文时用 fetch_page 打开其中某个链接再读。"
                 "引用时必须带上标题与 URL。")

    return {"ok": True, "error_type": None, "latency_ms": latency,
            "content": "\n".join(lines),
            "data": {"query": q, "engine": used, "results": results}}
