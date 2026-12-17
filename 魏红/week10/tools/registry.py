# -*- coding: utf-8 -*-
"""工具注册表：TOOL_IMPLS（怎么执行）与 TOOL_SPECS（模型看到什么）同名对应，dispatch 永不抛异常。"""
from . import basic, web_search

TOOL_IMPLS = {
    "web_search": web_search.web_search,
    "fetch_page": web_search.fetch_page,
    "get_current_time": basic.get_current_time,
    "calculate": basic.calculate,
}


def _spec(name, desc, props, required):
    return {"type": "function", "function": {"name": name, "description": desc,
                                              "parameters": {"type": "object", "properties": props, "required": required}}}


TOOL_SPECS = [
    _spec("web_search",
          "联网搜索，返回网页标题、链接、摘要。用于：最近发生的事、模型训练数据之后的新信息、需要查证的事实。"
          "多跳问题要拆开多次搜：先搜出中间答案，再用它构造下一次查询。不要用它做算术。",
          {"query": {"type": "string", "description": "搜索关键词；越具体越好，可带年份"},
           "limit": {"type": "integer", "description": "返回条数，默认 6"}}, ["query"]),
    _spec("fetch_page",
          "读取某个网页的正文（前几千字）。搜索摘要不够或需要核对数字、日期时，打开 web_search 返回的链接。",
          {"url": {"type": "string", "description": "完整网址，来自搜索结果"}}, ["url"]),
    _spec("get_current_time", "获取今天的日期和星期。用户说「最近」「今天」「本周」时先调用它，再换算成具体日期搜索。", {}, []),
    _spec("calculate", "计算纯算术表达式。凡需要算数都用它，不要心算；百分数写成小数。",
          {"expression": {"type": "string", "description": "如 (1230-1100)/1100*100"}}, ["expression"]),
]
TOOL_NAMES = [s["function"]["name"] for s in TOOL_SPECS]


def dispatch(name, args):
    impl = TOOL_IMPLS.get(name)
    if impl is None:
        return {"ok": False, "content": f"没有名为 {name} 的工具", "error_type": "exec_error", "latency_ms": 0}
    try:
        return impl(**args)
    except TypeError as e:
        return {"ok": False, "content": f"【参数错误】参数不匹配：{e}", "error_type": "param_error", "latency_ms": 0}
    except Exception as e:
        return {"ok": False, "content": f"工具执行异常：{type(e).__name__}: {e}", "error_type": "exec_error", "latency_ms": 0}
