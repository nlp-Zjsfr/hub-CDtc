"""工具定义与分发：web_search（联网搜索）+ read_page（网页正文读取）。"""
import time

from . import web

# Anthropic Messages API 的 tools 格式（name / description / input_schema）
TOOLS = [
    {
        "name": "web_search",
        "description": (
            "联网搜索网页。输入关键词，返回若干条结果（标题、链接、摘要）。"
            "适合需要最新信息、具体事实、或你不确定的知识时使用。"
            "拿到结果后可以用 read_page 读取某条链接的正文。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "搜索关键词"},
                "max_results": {
                    "type": "integer",
                    "description": "返回条数，默认 5，最多 10",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "read_page",
        "description": (
            "读取一个网页的正文（提取标题与纯文本，最多 max_chars 字）。"
            "输入必须是 http/https 链接；通常先用 web_search 拿到链接再读。"
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "要读取的网页链接"},
                "max_chars": {
                    "type": "integer",
                    "description": "最多返回多少字符，默认 4000",
                },
            },
            "required": ["url"],
        },
    },
]


def dispatch(name: str, args: dict) -> dict:
    """执行一个工具，返回 {"ok": bool, "content": str, "latency_ms": int}。

    永远不抛异常：失败也转成结构化结果，让 Agent 循环能继续。
    """
    t0 = time.perf_counter()
    args = args or {}
    try:
        if name == "web_search":
            results = web.web_search(args.get("query", ""), args.get("max_results", 5))
            if not results:
                return _res(True, "没有搜到结果。可以换一个关键词再试。", t0)
            lines = [f"共 {len(results)} 条结果："]
            for i, r in enumerate(results, 1):
                lines.append(f"[{i}] {r['title']}\n    {r['url']}\n    {r['snippet']}")
            return _res(True, "\n".join(lines), t0)

        if name == "read_page":
            res = web.fetch_page(args.get("url", ""), args.get("max_chars", 4000))
            if not res["ok"]:
                return _res(False, f"读取失败：{res['error']}", t0)
            content = f"标题：{res['title']}\n链接：{res['url']}\n正文：\n{res['text']}"
            return _res(True, content, t0)

        return _res(False, f"未知工具：{name}", t0)
    except Exception as e:  # 兜底，保证循环不断
        return _res(False, f"工具执行异常：{type(e).__name__}: {e}", t0)


def _res(ok: bool, content: str, t0: float) -> dict:
    return {
        "ok": ok,
        "content": content,
        "latency_ms": int((time.perf_counter() - t0) * 1000),
    }
