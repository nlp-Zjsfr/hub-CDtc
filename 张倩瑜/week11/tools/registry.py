"""六个工具：week09 的四个血缘工具，加上 week10 的检索与图。"""

from __future__ import annotations

import time

from tools.bridge import runtime

LINEAGE = {
    "joern_dataflow",
    "extract_code_entities",
    "semantic_embed",
    "verify_dependency",
}
REGULATION = {
    "search_regulation",
    "query_graph",
}


def get_specs() -> list[dict]:
    return runtime("week09").specs() + runtime("week10").specs()


def dispatch(tool: str, args: dict | None) -> dict:
    started = time.perf_counter()
    args = args if isinstance(args, dict) else {}
    if tool in LINEAGE:
        payload = runtime("week09").dispatch(tool, args)
    elif tool in REGULATION:
        payload = runtime("week10").dispatch(tool, args)
    else:
        payload = {
            "ok": False,
            "error_type": "exec_error",
            "content": (
                f"【工具·调用失败】没有名为 {tool} 的工具。\n"
                "为什么：名称不在六个工具之内。\n"
                "下一步：改用 joern_dataflow、extract_code_entities、semantic_embed、"
                "verify_dependency、search_regulation、query_graph 之一。\n"
                "注意：不要把这次失败写成一条血缘。"
            ),
        }
    payload["latency_ms"] = int(payload.get("latency_ms") or (time.perf_counter() - started) * 1000)
    payload.setdefault("ok", False)
    payload.setdefault("error_type", None if payload["ok"] else "exec_error")
    payload.setdefault("content", "")
    return payload
