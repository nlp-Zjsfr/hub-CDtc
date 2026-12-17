"""
MCP Server：把同一套工具以 MCP 协议暴露出去（stdio JSON-RPC）。

MCP 的价值就体现在这个文件：
  工具不再是「写进 prompt 的一大段 schema」，而是一个独立进程声明出来的能力清单。
  客户端连上来 `list_tools` 就能自动发现这四个工具——
  以后加工具只改这个 server，Agent 侧一行不动。

一个必须讲清楚的限制：MCP 通道默认只能传文本。
所以这里把 {ok, error_type, content} 整体序列化成 JSON 字符串发出去，
客户端再解析回来。如果偷懒只发 content，失败态就丢了，
Agent 会把「查不到」当成「查到了但没内容」——这正是要演示的坑。
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from mcp.server.fastmcp import FastMCP  # noqa: E402

from tools import registry  # noqa: E402

# 默认 INFO 会把每次请求都打到 stderr，跑评测时刷屏、淹没真正要看的结果。
logging.getLogger("mcp").setLevel(logging.WARNING)

mcp = FastMCP("web-research-tools")


def _wrap(name: str, args: dict) -> str:
    """统一包装：把 ok / error_type / content 一起序列化，避免失败态在协议层丢失。"""
    r = registry.dispatch(name, args)
    return json.dumps(
        {"ok": r.get("ok"), "error_type": r.get("error_type"), "content": r.get("content", "")},
        ensure_ascii=False,
    )


@mcp.tool()
def web_search(query: str, top_k: int = 5, engine: str = "auto") -> str:
    """联网搜索网页，返回若干条标题、链接与摘要。engine 可选 auto/bing/duckduckgo/tavily。"""
    return _wrap("web_search", {"query": query, "top_k": top_k, "engine": engine})


@mcp.tool()
def fetch_page(url: str, max_chars: int = 4000) -> str:
    """抓取一个 http/https 网址的正文并转成纯文本。max_chars 控制返回的最大字符数。"""
    return _wrap("fetch_page", {"url": url, "max_chars": max_chars})


@mcp.tool()
def get_current_time(timezone_name: str = "Asia/Shanghai") -> str:
    """获取当前日期与时间。timezone_name 默认 Asia/Shanghai，也支持 UTC。"""
    return _wrap("get_current_time", {"timezone_name": timezone_name})


@mcp.tool()
def calculate(expression: str) -> str:
    """计算算术表达式，如 (1234-987)/987*100；支持 + - * / % ** 与 sqrt/log/abs 等。"""
    return _wrap("calculate", {"expression": expression})


if __name__ == "__main__":
    # 默认走 stdio：由客户端拉起进程、通过标准输入输出通信，不需要端口
    mcp.run()
