# -*- coding: utf-8 -*-
"""主代理和子代理都能用的基础工具（搜索、读网页、时间、计算，沿用 week10）。"""
from harness.toolbox import Tool, Toolbox

from . import basic, web_search


def build_base_toolbox():
    box = Toolbox()
    box.add(Tool(
        "web_search",
        "联网搜索，返回网页标题、链接、摘要。用于最近发生的事和需要查证的事实。",
        {"query": {"type": "string", "description": "搜索关键词，可带年份"},
         "limit": {"type": "integer", "description": "返回条数，默认 6"}}, ["query"], web_search.web_search))
    box.add(Tool(
        "fetch_page", "读取网页正文前几千字。摘要不够或要核对数字时用。",
        {"url": {"type": "string", "description": "来自搜索结果的完整网址"}}, ["url"], web_search.fetch_page))
    box.add(Tool("get_current_time", "获取今天的日期和星期。", {}, [], basic.get_current_time))
    box.add(Tool("calculate", "计算纯算术表达式。",
                 {"expression": {"type": "string", "description": "如 (1230-1100)/1100*100"}},
                 ["expression"], basic.calculate))
    return box
