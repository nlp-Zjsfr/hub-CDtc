"""
工具注册表：schema 与实现只在这里定义一次，三种接入方式共用。

为什么集中在一处：
  Function Call / CLI / MCP 如果各写一份工具定义，就会出现
  「FC 里叫 web_search、CLI 里叫 search、MCP 里叫 webSearch」这种漂移，
  对比三种接入方式时完全对不上。名字、参数、返回结构在这里定一次。

工具描述（description）是写给模型看的路由信号，不是写给人看的说明书。
每条描述都写清三件事：什么时候用它、什么时候**别**用它（点名另一个工具）、返回什么形状。

四个工具的分工：
  web_search      联网找「有哪些来源」（入口）
  fetch_page      打开某个来源读正文（下一跳）
  get_current_time 把相对时间钉成具体日期
  calculate       把算式交给工具算，别让模型心算
"""

from __future__ import annotations

from . import misc, web_page, web_search
from . import mock_store

# ---------------------------------------------------------------- 实现

TOOL_IMPLS = {
    "web_search": web_search.web_search,
    "fetch_page": web_page.fetch_page,
    "get_current_time": misc.get_current_time,
    "calculate": misc.calculate,
}

# ---------------------------------------------------------------- Schema

TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "联网搜索网页，返回若干条「标题 + 链接 + 摘要」。"
                "凡是需要最新或事实性信息（新闻、价格、版本、政策、人物、事件）时，先用它。"
                "\n不要用于："
                "① 已经拿到一个具体链接、要看它正文 → 用 fetch_page；"
                "② 问今天是几号 → 用 get_current_time；"
                "③ 纯计算 → 用 calculate。"
                "\n摘要通常不完整：需要细节请接着 fetch_page 打开其中某条链接。"
                "不要在没调用工具的情况下凭记忆回答实时问题。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "搜索关键词，用「主体 + 限定词」组合（如「DeepSeek V4 发布 时间」），"
                                       "不要写成完整句子。",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "返回条数，默认 5，最多 10。够用即可，多了会挤占上下文。",
                    },
                    "engine": {
                        "type": "string",
                        "enum": ["auto", "tavily", "bing", "duckduckgo"],
                        "description": "搜索引擎。默认 auto 自动降级（tavily→bing→duckduckgo），"
                                       "一般不用改。",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_page",
            "description": (
                "抓取一个网址的正文并转成纯文本，用于从搜索结果里「点进去读全文」。"
                "需要具体数字、日期、原话时用它——摘要里常常没有这些。"
                "\n不要用于：还不知道该看哪个网站 → 先 web_search。"
                "\n返回会标明正文长度与是否被截断；被截断了就把 max_chars 调大再取一次。"
                "拿不到正文（JS 渲染页/附件）时如实说这个来源不可用，不要猜内容。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "完整网址，必须带 http/https，通常来自 web_search 的结果。",
                    },
                    "max_chars": {
                        "type": "integer",
                        "description": "返回正文的最大字符数，默认 4000，范围 500–20000。",
                    },
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": (
                "获取当前的日期与时间。你的训练数据里没有「今天」，"
                "所以用户说「最近」「今天」「今年」时，先用它确认日期，"
                "再把相对时间换算成具体日期写进搜索词。"
                "\n不要用于：查历史事件时间 → 用 web_search。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "timezone_name": {
                        "type": "string",
                        "description": "时区名，默认 Asia/Shanghai，也支持 UTC。",
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": (
                "计算一个算术表达式，保证结果准确、可复现。"
                "当你需要把搜索到的数字做加减乘除、百分比、增长率、单位换算时用它，不要心算。"
                "\n支持 + - * / // % **、括号，以及 sqrt/log/abs/round/min/max 等函数。"
                "\n不要用于：符号推导或非数值问题。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Python 写法的算式，如 (1234-987)/987*100。",
                    },
                },
                "required": ["expression"],
            },
        },
    },
]


def get_python_schema() -> list[dict]:
    """原样返回 OpenAI function-calling 的 tools 字段。"""
    return TOOL_SPECS


def get_specs() -> list[dict]:
    """给 Python 侧（CLI / MCP / 前端）用的精简视图。"""
    out = []
    for spec in TOOL_SPECS:
        fn = spec["function"]
        out.append({
            "name": fn["name"],
            "description": fn["description"],
            "params": fn["parameters"]["properties"],
            "required": fn["parameters"].get("required", []),
        })
    return out


def dispatch(name: str, args: dict) -> dict:
    """
    执行一个工具。**永远不抛异常**：失败也要变成结构化结果。

    理由：一次工具失败不该打断整条 Agent 循环。要让人看到的是
    「失败了 → 模型怎么反应 → 还能不能给出答案」，而不是一段栈回溯。
    """
    impl = TOOL_IMPLS.get(name)
    if impl is None:
        return {"ok": False, "content": f"没有名为 {name} 的工具",
                "error_type": "exec_error", "latency_ms": 0, "data": None}

    if mock_store.enabled():
        hit = mock_store.lookup(name, args)
        if hit is not None:
            return hit

    try:
        return impl(**(args or {}))
    except TypeError as exc:            # 参数名/类型对不上：属于模型的参数幻觉
        return {"ok": False, "content": f"参数不匹配：{exc}",
                "error_type": "exec_error", "latency_ms": 0, "data": None}
    except Exception as exc:  # noqa: BLE001 - 兜底，保证循环不断
        return {"ok": False, "content": f"工具执行异常：{type(exc).__name__}: {exc}",
                "error_type": "exec_error", "latency_ms": 0, "data": None}
