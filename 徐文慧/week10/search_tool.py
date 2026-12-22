"""
联网搜索 / 网页抓取工具：调用 DeepSeek Search & Fetch API。

文档：https://api-docs.deepseek.com/zh-cn/guides/search/
  POST /v1/tools/search  — 按 query 搜网页，返回结构化结果
  POST /v1/tools/fetch   — 抓取单个 URL，返回 Markdown 正文

这是 Agent 侧自己执行的工具（不是对话里的服务端 deepseek_web_search），
所以模型决定「搜不搜、搜什么、要不要打开链接」的全过程都看得见。
"""

from __future__ import annotations

import json
import os
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

SEARCH_URL = "https://api.deepseek.com/v1/tools/search"
FETCH_URL = "https://api.deepseek.com/v1/tools/fetch"
DEFAULT_TIMEOUT = 30.0
# 给模型读的摘要截断，避免一次搜索吃光上下文
SUMMARY_CHARS = 500
CONTENT_CHARS = 2500

WEB_SEARCH_SPEC = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": (
            "用 DeepSeek 搜索引擎联网检索网页，返回标题、链接、摘要。"
            "用于需要最新信息、公开事实、新闻或资料出处的问题。"
            "\n不要用于：单位换算 → 用 unit_convert；已有具体 URL 要读正文 → 用 fetch_url。"
            "\n查不到时如实说查不到，不要编造网页内容。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "搜索词。尽量短而具体；可用 site: / after: / lang: 等语法。"
                        "示例：DeepSeek V4 发布 after:2025"
                    ),
                },
                "count": {
                    "type": "integer",
                    "description": "返回条数，默认 5，最多 10。",
                },
                "ori_question": {
                    "type": "string",
                    "description": "用户原始问题（可选），有助于理解搜索意图。",
                },
            },
            "required": ["query"],
        },
    },
}

FETCH_URL_SPEC = {
    "type": "function",
    "function": {
        "name": "fetch_url",
        "description": (
            "抓取指定网页，返回标题与 Markdown 正文摘要。"
            "用于已经从 web_search 拿到链接、需要核对原文细节时。"
            "\n不要用于：还没有具体 URL 时先盲抓 → 先用 web_search。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "完整的 http(s) 链接，例如 https://example.com/article",
                },
            },
            "required": ["url"],
        },
    },
}


def _api_key() -> str:
    key = (
        os.getenv("LLM_API_KEY")
        or os.getenv("DEEPSEEK_API_KEY")
        or ""
    ).strip()
    if not key:
        raise RuntimeError("未配置 API Key（LLM_API_KEY 或 DEEPSEEK_API_KEY）")
    try:
        key.encode("ascii")
    except UnicodeEncodeError as e:
        raise RuntimeError(
            "API Key 含非 ASCII 字符（常见原因：把示例占位符原样粘贴了）。"
            "请换成真实 Key：$env:LLM_API_KEY = \"sk-xxxxxxxx\""
        ) from e
    if "你的" in key or key in {"sk-xxxx", "sk-your-key"}:
        raise RuntimeError(
            "API Key 仍是占位符。请设置真实 DeepSeek Key 后再跑 --live-search。"
        )
    return key


def _post_json(url: str, payload: dict, timeout: float = DEFAULT_TIMEOUT) -> tuple[int, dict | str]:
    """发 JSON POST。返回 (status_code, parsed_json_or_raw_text)。"""
    key = _api_key()

    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = Request(
        url,
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
    )
    # 尊重环境代理（公司网常用 HTTP_PROXY），同时允许 NO_PROXY
    opener = build_opener(ProxyHandler())
    try:
        with opener.open(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            status = getattr(resp, "status", 200) or 200
            try:
                return status, json.loads(raw)
            except json.JSONDecodeError:
                return status, raw
    except HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace") if e.fp else ""
        try:
            return e.code, json.loads(raw) if raw else {"error": {"message": str(e)}}
        except json.JSONDecodeError:
            return e.code, raw or str(e)


def _clip(text: str, limit: int) -> str:
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


def _error_message(status: int, data: dict | str) -> str:
    if isinstance(data, dict):
        err = data.get("error") or {}
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])
        return json.dumps(data, ensure_ascii=False)[:200]
    return str(data)[:200]


def web_search(
    query: str,
    count: int = 5,
    ori_question: str | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    q = (query or "").strip()
    count = max(1, min(int(count or 5), 10))

    def pack(ok: bool, content: str, error_type: str | None, **extra) -> dict[str, Any]:
        out = {
            "ok": ok,
            "content": content,
            "error_type": error_type,
            "latency_ms": int((time.perf_counter() - started) * 1000),
        }
        out.update(extra)
        return out

    if not q:
        return pack(
            False,
            "【联网搜索】参数错误：query 为空。请给一个具体搜索词。不要编造网页内容。",
            "exec_error",
        )

    payload: dict[str, Any] = {
        "query": q,
        "count": count,
        "need_content": False,
    }
    if ori_question and str(ori_question).strip():
        payload["ori_question"] = str(ori_question).strip()[:10000]

    try:
        status, data = _post_json(SEARCH_URL, payload)
    except Exception as e:
        detail = f"{type(e).__name__}: {e}"
        hint = "请检查网络/代理与 API Key；不要编造网页内容。"
        if "407" in detail or "Proxy" in detail:
            hint = (
                "公司代理 407 需认证。可设 "
                '$env:HTTP_PROXY="http://用户名:密码@代理:8080"，'
                "或清掉代理后用热点；不要编造网页内容。"
            )
        return pack(
            False,
            f"【联网搜索】请求失败：{detail}。{hint}",
            "timeout" if isinstance(e, (TimeoutError, URLError)) else "exec_error",
        )

    if status != 200 or not isinstance(data, dict):
        return pack(
            False,
            f"【联网搜索】接口返回 HTTP {status}：{_error_message(status, data)}。"
            "不要编造网页内容。",
            "exec_error",
        )

    results = data.get("results") or []
    if not results:
        return pack(
            False,
            f"【联网搜索】关键词 `{q}` 没有匹配结果。可换更短或更具体的词重试；不要编造。",
            "empty",
            data={"query": q, "results": []},
        )

    lines = [f"【联网搜索】query=`{q}`，共 {len(results)} 条（DeepSeek Search）："]
    slim = []
    for i, item in enumerate(results, 1):
        title = (item.get("title") or "").strip() or "(无标题)"
        url = (item.get("url") or "").strip()
        site = item.get("site_name") or ""
        date = item.get("date") or ""
        summary = _clip(item.get("summary") or item.get("snippet") or "", SUMMARY_CHARS)
        score = item.get("rerank_score")
        meta = []
        if site:
            meta.append(str(site))
        if date:
            meta.append(str(date)[:10])
        if score is not None:
            meta.append(f"score={score}")
        meta_s = f"（{' · '.join(meta)}）" if meta else ""
        lines.append(f"{i}. {title}{meta_s}\n   链接：{url}\n   摘要：{summary}")
        slim.append({
            "title": title,
            "url": url,
            "summary": summary,
            "site_name": site,
            "date": date,
            "rerank_score": score,
        })

    lines.append("回答时请引用标题与链接；需要原文细节可再调 fetch_url。不要编造未出现的内容。")
    return pack(True, "\n".join(lines), None, data={"query": q, "results": slim})


def fetch_url(url: str) -> dict[str, Any]:
    started = time.perf_counter()
    u = (url or "").strip()

    def pack(ok: bool, content: str, error_type: str | None, **extra) -> dict[str, Any]:
        out = {
            "ok": ok,
            "content": content,
            "error_type": error_type,
            "latency_ms": int((time.perf_counter() - started) * 1000),
        }
        out.update(extra)
        return out

    if not u.startswith(("http://", "https://")):
        return pack(
            False,
            f"【网页抓取】参数错误：`{u}` 不是合法 http(s) URL。不要编造正文。",
            "exec_error",
        )

    try:
        status, data = _post_json(FETCH_URL, {"url": u})
    except Exception as e:
        return pack(
            False,
            f"【网页抓取】请求失败：{type(e).__name__}: {e}。不要编造正文。",
            "timeout" if isinstance(e, (TimeoutError, URLError)) else "exec_error",
        )

    if status != 200 or not isinstance(data, dict):
        return pack(
            False,
            f"【网页抓取】接口返回 HTTP {status}：{_error_message(status, data)}。"
            "目标站可能不可用或被拦截；不要编造正文。",
            "exec_error",
        )

    title = (data.get("title") or "").strip() or "(无标题)"
    body = _clip(data.get("content") or "", CONTENT_CHARS)
    if not body:
        return pack(
            False,
            f"【网页抓取】`{u}` 没有可提取的正文。不要编造。",
            "empty",
            data={"url": u, "title": title, "content": ""},
        )

    content = (
        f"【网页抓取】标题：{title}\n链接：{u}\n正文摘要：\n{body}\n"
        "请基于以上正文作答，并注明来源链接；不要编造未出现的内容。"
    )
    return pack(True, content, None, data={"url": u, "title": title, "content": body})
