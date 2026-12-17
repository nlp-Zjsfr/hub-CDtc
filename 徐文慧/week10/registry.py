"""工具注册表：schema 与实现一处定义，Agent 循环只认这一份。"""

from __future__ import annotations

from typing import Any

from search_tool import FETCH_URL_SPEC, WEB_SEARCH_SPEC, fetch_url, web_search
from unit_tool import TOOL_SPEC as UNIT_SPEC
from unit_tool import unit_convert

TOOL_IMPLS = {
    "web_search": web_search,
    "fetch_url": fetch_url,
    "unit_convert": unit_convert,
}

TOOL_SPECS = [WEB_SEARCH_SPEC, FETCH_URL_SPEC, UNIT_SPEC]


def get_openai_tools() -> list[dict]:
    return TOOL_SPECS


def tool_names() -> list[str]:
    return [s["function"]["name"] for s in TOOL_SPECS]


def dispatch(name: str, args: dict) -> dict[str, Any]:
    impl = TOOL_IMPLS.get(name)
    if impl is None:
        return {
            "ok": False,
            "content": f"没有名为 {name} 的工具。可用：{', '.join(tool_names())}。不要编造。",
            "error_type": "exec_error",
            "latency_ms": 0,
        }
    try:
        return impl(**args)
    except TypeError as e:
        return {
            "ok": False,
            "content": f"工具 `{name}` 参数不匹配：{e}。请按 schema 重发。不要编造。",
            "error_type": "exec_error",
            "latency_ms": 0,
        }
    except Exception as e:
        return {
            "ok": False,
            "content": f"工具 `{name}` 执行异常：{type(e).__name__}: {e}。不要编造。",
            "error_type": "exec_error",
            "latency_ms": 0,
        }
