"""
DeepSeek 联网搜索接口封装。

接口：POST https://api.deepseek.com/v1/tools/search
  request : {"query": "...", "count": 5}
  response: {"results": [{title, url, summary, date, site_name, ...}]}
计费：5 元 / 1000 次成功请求（失败或无结果不计费）。
"""

import os

import requests

DEFAULT_BASE_URL = "https://api.deepseek.com"
MAX_QUERY_LEN = 128


class SearchError(RuntimeError):
    """搜索失败。上层把它转成观察结果喂回模型，而不是中断 Agent 循环。"""


def _api_key() -> str:
    key = os.getenv("DEEPSEEK_API_KEY") or os.getenv("LLM_API_KEY")
    if not key:
        raise SearchError("未配置 DEEPSEEK_API_KEY（或 LLM_API_KEY）环境变量")
    return key


def _explain_http_error(status: int, text: str) -> str:
    hints = {
        400: "请求参数不合法：query 需 1~128 字符，count 需 1~50",
        401: "API Key 无效：检查 DEEPSEEK_API_KEY 是否正确",
        402: "账户余额不足，无法调用搜索接口",
        429: "触发限速（100 QPS），稍后重试",
    }
    return f"HTTP {status}：{hints.get(status, '搜索接口返回错误')}\n原文：{text[:200]}"


def _validate(query: str) -> str:
    query = (query or "").strip()
    if not query:
        raise SearchError("query 不能为空")
    if len(query) > MAX_QUERY_LEN:
        raise SearchError(f"query 过长（{len(query)} 字符，上限 {MAX_QUERY_LEN}），请拆成多个查询")
    return query


def _normalize(raw: list[dict]) -> list[dict]:
    """只保留对回答有用的字段，丢掉 site_icon 等占体积的噪音。"""
    return [
        {
            "title": (r.get("title") or "").strip(),
            "url": (r.get("url") or "").strip(),
            "summary": (r.get("summary") or r.get("snippet") or "").strip(),
            "date": r.get("date") or "",
            "site": r.get("site_name") or "",
        }
        for r in raw
    ]


def search(query: str, count: int = 5, timeout: float = 30.0) -> list[dict]:
    """调用一次搜索接口，返回精简后的结果列表。"""
    query = _validate(query)
    count = max(1, min(int(count or 5), 50))
    base_url = os.getenv("DEEPSEEK_BASE_URL", DEFAULT_BASE_URL).rstrip("/")

    try:
        resp = requests.post(
            f"{base_url}/v1/tools/search",
            headers={"Authorization": f"Bearer {_api_key()}",
                     "Content-Type": "application/json"},
            json={"query": query, "count": count},
            timeout=timeout,
        )
    except requests.RequestException as e:
        raise SearchError(f"网络请求失败：{type(e).__name__}: {e}") from e

    if resp.status_code != 200:
        raise SearchError(_explain_http_error(resp.status_code, resp.text))

    try:
        return _normalize(resp.json().get("results") or [])
    except ValueError as e:
        raise SearchError(f"返回体不是合法 JSON：{resp.text[:200]}") from e


def format_for_model(query: str, results: list[dict]) -> str:
    """结果转成给模型读的文本。比 JSON 省 token，也更接近模型见惯的搜索列表。"""
    if not results:
        return f"搜索「{query}」没有返回结果。建议换更短的关键词或改用英文再试。"

    lines = [f"搜索「{query}」返回 {len(results)} 条："]
    for i, r in enumerate(results, start=1):
        meta = " —— ".join(x for x in (r["site"], r["date"]) if x)
        lines.append(f"\n[{i}] {r['title']}" + (f"（{meta}）" if meta else ""))
        lines.append(f"    URL: {r['url']}")
        if r["summary"]:
            lines.append(f"    摘要: {r['summary'][:600]}")
    return "\n".join(lines)
