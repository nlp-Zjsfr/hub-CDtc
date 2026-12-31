"""
Web 搜索工具：调用 DeepSeek Search API，查询互联网上的实时/外部信息。

第三个工具（另外两个：search_report / query_graph）。边界：
  - 年报里的数字、指标、原文 → search_report
  - 股权关系、关联交易的多跳/聚合/时序/否证 → query_graph
  - 年报覆盖不到的实时/外部信息 → web_search

API：
  POST https://api.deepseek.com/v1/tools/search
  请求体 {query, count, need_content}
  返回 results[]：title / url / snippet / summary / content / site_name / date / authority
  鉴权复用 DeepSeek API Key；计费 5 元 / 1000 次成功请求（失败、无结果不计费）。

环境变量：
  DEEPSEEK_API_KEY            必填；未设置时回退 LLM_API_KEY
  DEEPSEEK_SEARCH_BASE_URL    可选，默认 https://api.deepseek.com
  DEEPSEEK_SEARCH_TIMEOUT     可选，默认 20 秒

为什么不用 chat 请求里的 deepseek_web_search 服务端工具：
  官方文档说明它面向 Chatbot 对话场景，与自定义 function tools 混用有限制；
  Agent 场景应直接调用本 Search 接口。
"""

from __future__ import annotations

import os
import time
from datetime import datetime, timedelta, timezone

import requests

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_TIMEOUT = 20.0
DEFAULT_TOP_K = 5
MAX_TOP_K = 10
MAX_RETRIES = 2

# recency 参数 → 天数（Date filter 由搜索语法 after:YYYY-MM-DD 实现）
_RECENCY_DAYS = {"day": 1, "week": 7, "month": 30, "year": 365}


def _fail(content: str, error_type: str, started: float) -> dict:
    return {
        "ok": False,
        "content": content,
        "error_type": error_type,
        "latency_ms": int((time.perf_counter() - started) * 1000),
        "data": None,
    }


def _api_key() -> str:
    return (os.getenv("DEEPSEEK_API_KEY") or os.getenv("LLM_API_KEY") or "").strip()


def _search_url() -> str:
    base = (os.getenv("DEEPSEEK_SEARCH_BASE_URL") or DEFAULT_BASE_URL).strip().rstrip("/")
    if base.endswith("/v1"):
        return base + "/tools/search"
    return base + "/v1/tools/search"


def _timeout() -> float:
    try:
        value = float(os.getenv("DEEPSEEK_SEARCH_TIMEOUT", str(DEFAULT_TIMEOUT)))
        return value if value > 0 else DEFAULT_TIMEOUT
    except ValueError:
        return DEFAULT_TIMEOUT


def _err_detail(resp) -> str:
    """从 OpenAI 兼容错误体里取 message，取不到就退回原文前 200 字。"""
    try:
        body = resp.json()
        err = body.get("error") or {}
        if isinstance(err, dict):
            return str(err.get("message") or err.get("code") or "")
    except Exception:
        pass
    return (resp.text or "").strip()[:200]


def web_search(query: str, top_k: int = DEFAULT_TOP_K, need_content: bool = False,
               recency: str = "") -> dict:
    """
    在互联网上搜索，返回带标题、URL、日期与摘要的结果。

    query 支持 Search API 的搜索语法：site:xxx、after:YYYY-MM-DD、before:YYYY-MM-DD、
    lang:zh、\"精确短语\"、-关键词 等。
    recency 是便捷参数：day / week / month / year，内部转成 after:YYYY-MM-DD。
    """
    started = time.perf_counter()

    query = (query or "").strip()
    if not query:
        return _fail("query 不能为空", "bad_args", started)

    try:
        top_k = int(top_k or DEFAULT_TOP_K)
    except (TypeError, ValueError):
        top_k = DEFAULT_TOP_K
    top_k = max(1, min(top_k, MAX_TOP_K))

    if isinstance(need_content, str):
        need_content = need_content.strip().lower() in {"1", "true", "yes", "on"}
    need_content = bool(need_content)

    recency = (recency or "").strip().lower()
    if recency:
        days = _RECENCY_DAYS.get(recency)
        if days is None:
            return _fail("recency 只能是 day / week / month / year 之一", "bad_args", started)
        if "after:" not in query.lower():
            cutoff = (datetime.now(timezone.utc).date() - timedelta(days=days)).isoformat()
            query = f"{query} after:{cutoff}"

    key = _api_key()
    if not key:
        return _fail(
            "未配置 DEEPSEEK_API_KEY（或 LLM_API_KEY），无法调用 web_search。",
            "exec_error", started,
        )

    url = _search_url()
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }
    payload = {
        "query": query,
        "count": top_k,
        "need_content": need_content,
    }
    timeout = _timeout()

    body: dict = {}
    last_err = ""
    for attempt in range(MAX_RETRIES + 1):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
        except requests.Timeout:
            last_err = "timeout"
            if attempt < MAX_RETRIES:
                time.sleep(0.5 * (attempt + 1))
                continue
            return _fail(
                f"搜索请求超时（{timeout:g} 秒，已重试 {MAX_RETRIES} 次）。先换更短的关键词，"
                f"或稍后再试。",
                "timeout", started,
            )
        except requests.RequestException as e:
            last_err = f"{type(e).__name__}: {e}"
            if attempt < MAX_RETRIES:
                time.sleep(0.5 * (attempt + 1))
                continue
            return _fail(
                f"搜索请求失败（网络异常，已重试 {MAX_RETRIES} 次）：{last_err}",
                "exec_error", started,
            )

        status = resp.status_code
        if status == 200:
            try:
                body = resp.json()
            except ValueError as e:
                return _fail(f"Search API 返回的不是合法 JSON：{e}", "exec_error", started)
            break

        # 408 / 429 / 5xx 可重试；其他 4xx 直接失败，重试也没用
        if status in (408, 429) or 500 <= status < 600:
            last_err = f"HTTP {status}"
            if attempt < MAX_RETRIES:
                time.sleep(0.5 * (attempt + 1))
                continue
            return _fail(
                f"Search API 暂时不可用（HTTP {status}，已重试 {MAX_RETRIES} 次）："
                f"{_err_detail(resp)}",
                "exec_error", started,
            )

        detail = _err_detail(resp)
        if status == 401:
            return _fail(f"DeepSeek API Key 无效或缺失（HTTP 401）。{detail}".strip(),
                         "exec_error", started)
        if status == 402:
            return _fail(f"DeepSeek 账号余额不足（HTTP 402），请充值后重试。{detail}".strip(),
                         "exec_error", started)
        return _fail(f"Search API 请求失败（HTTP {status}）：{detail}", "exec_error", started)
    else:
        return _fail(f"Search API 请求失败（{last_err}）", "exec_error", started)

    results = body.get("results") if isinstance(body, dict) else None
    ms = int((time.perf_counter() - started) * 1000)

    if not isinstance(results, list) or not results:
        # 空结果与接口故障必须分开措辞：空结果是「没有找到」，不是工具坏了
        return {
            "ok": True,
            "error_type": "empty",
            "latency_ms": ms,
            "content": (
                f"未搜索到与「{query}」相关的网页结果。"
                f"请如实说明查不到，不要用记忆补充。"
            ),
            "data": {"query": query, "results": []},
        }

    results = results[:top_k]
    lines = [f"搜索到 {len(results)} 条网页结果（query={query}）："]
    items = []

    for i, r in enumerate(results, 1):
        if not isinstance(r, dict):
            continue
        title = (r.get("title") or "").strip() or "(无标题)"
        link = (r.get("url") or "").strip()
        site = (r.get("site_name") or "").strip() or "未知站点"
        published = r.get("date") or "未知"
        summary = (r.get("summary") or r.get("snippet") or "").strip()
        if not summary:
            summary = "（无摘要）"

        item = {
            "rank": i,
            "title": title,
            "url": link,
            "date": r.get("date"),
            "site_name": r.get("site_name"),
            "summary": summary[:800],
            "authority": r.get("authority"),
            "rerank_score": r.get("rerank_score"),
        }

        lines.append(
            f"[{i}] {title}\n"
            f"来源: {site} | 日期: {published} | URL: {link}\n"
            f"摘要: {summary[:800]}"
        )

        if need_content:
            content = (r.get("content") or "").strip()
            if content:
                item["content_chars"] = len(content)
                lines.append("正文节选: " + content[:2000].replace("\n", " "))

        items.append(item)

    lines.append(
        "回答时必须引用来源的标题、URL 与发布日期（日期未知时说明未知）；"
        "只依据以上结果作答，不要编造。"
    )

    return {
        "ok": True,
        "error_type": None,
        "latency_ms": ms,
        "content": "\n\n".join(lines),
        "data": {"query": query, "results": items},
    }
