"""联网搜索工具：向维基百科公开接口发请求，返回标题、摘要和链接。"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.parse
import urllib.request
from html import unescape
from typing import Any

USER_AGENT = "Week10SearchAgent/1.0 (course homework; educational use)"
SEARCH_URL = "https://zh.wikipedia.org/w/api.php"
REQUEST_TIMEOUT = 12


def _strip_html(text: str) -> str:
    """维基搜索摘要里会带 <span> 高亮标签，展示前去掉。"""
    cleaned = re.sub(r"<[^>]+>", "", text or "")
    return unescape(cleaned).strip()


def web_search(query: str, limit: int = 3) -> dict[str, Any]:
    """
    按关键词搜索网页摘要。

    返回结构固定成 {ok, query, results} 或 {ok, error}，
    方便 Agent 把观察结果原样塞回下一步思考。
    """
    query = (query or "").strip()
    if not query:
        return {"ok": False, "error": "搜索词不能为空"}

    limit = max(1, min(int(limit), 5))
    params = urllib.parse.urlencode(
        {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srlimit": limit,
            "format": "json",
            "utf8": 1,
        }
    )
    request = urllib.request.Request(
        f"{SEARCH_URL}?{params}",
        headers={"User-Agent": USER_AGENT},
    )

    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as error:
        return {"ok": False, "error": f"网络请求失败：{error}"}
    except json.JSONDecodeError:
        return {"ok": False, "error": "接口返回的不是合法 JSON"}

    hits = payload.get("query", {}).get("search", [])
    results = []
    for item in hits:
        title = item.get("title", "")
        results.append(
            {
                "title": title,
                "snippet": _strip_html(item.get("snippet", "")),
                "url": f"https://zh.wikipedia.org/wiki/{urllib.parse.quote(title)}",
            }
        )

    if not results:
        return {"ok": True, "query": query, "results": [], "note": "没有搜到相关条目"}

    return {"ok": True, "query": query, "results": results}


TOOL_SPECS = [
    {
        "name": "web_search",
        "description": "在互联网上搜索公开资料。用户需要最新事实、名词解释或外部出处时使用。",
        "parameters": {
            "query": "搜索关键词，尽量短，例如：检索增强生成",
            "limit": "返回条数，默认 3，最多 5",
        },
    }
]

TOOL_FUNCTIONS = {
    "web_search": web_search,
}


def dispatch_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """按工具名调用函数。未知工具或缺参数会变成结构化错误。"""
    function = TOOL_FUNCTIONS.get(name)
    if function is None:
        return {"ok": False, "error": f"未知工具：{name}"}
    try:
        return function(**arguments)
    except TypeError as error:
        return {"ok": False, "error": f"参数不正确：{error}"}
