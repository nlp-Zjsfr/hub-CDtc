"""两个工具。单点事实走检索，关系走图。"""

from __future__ import annotations

import time

from tools import kg, messages, rag

_FUNCS = {
    "search_regulation": rag.search_regulation,
    "query_graph": kg.query_graph,
}


def get_specs() -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": "search_regulation",
                "description": (
                    "在已下载的 Basel CRE/MAR 与 OSFI CAR 章节里检索一段原文。"
                    "用来回答一个数字、一个定义、某一段怎么写。"
                    "不要用它回答多跳关系、组件一共有几个、哪个版本在生效、或者某条关系在不在："
                    "那些用 query_graph。检索永远返回最相似的几段，不能表示「没有这条关系」。"
                    "query 用英文术语。中文问题可以原样传入，工具会补 PD、CCF、expected shortfall。"
                    "向量路是 Qwen3-Embedding-0.6B，存在 FAISS IndexFlatIP 里，归一化后内积即余弦。"
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "检索词。例如 credit conversion factor，或 expected shortfall 97.5。"},
                        "family": {
                            "type": "string",
                            "description": "可选过滤：credit_sa、credit_irb、credit_ccr、market_sa、market_ima、market_framework、frtb_publication。",
                        },
                        "regulator": {"type": "string", "description": "可选。BIS 或 OSFI。"},
                        "mode": {"type": "string", "description": "vector、bm25 或 hybrid。默认 hybrid。"},
                        "top_k": {"type": "integer", "description": "1 到 5，默认 5。"},
                        "include_scheduled": {
                            "type": "boolean",
                            "description": "默认 false。问尚未生效的 CRE32 2028 版本时设为 true。",
                        },
                    },
                    "required": ["query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "query_graph",
                "description": (
                    "在监管关系图上查询。op 四选一："
                    "chain 多跳（start 到 goal）；"
                    "components 某个节点的组件全集（市场风险标准法用 node=FRTB SA；IRB 风险成分用 node=CRE32、rel=CALCULATES）；"
                    "timeline 版本是否已生效（CRE32 或 d457）；"
                    "exists 两个节点之间有没有某条关系，没有也是明确答案。"
                    "不要用它查一个风险权重数字或大段原文，那是 search_regulation。"
                    "图里没有的边不要补。"
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "op": {"type": "string", "description": "chain、components、timeline、exists。"},
                        "start": {"type": "string", "description": "chain 的起点。例如 OSFI chapter 5。"},
                        "goal": {"type": "string", "description": "chain 的终点。例如 CRE32。"},
                        "node": {"type": "string", "description": "components 或 timeline 的节点。"},
                        "rel": {"type": "string", "description": "exists 的关系名，或 components 要看的关系。例如 REQUIRES、COMPONENT_OF、CALCULATES。"},
                        "src": {"type": "string", "description": "exists 的起点。"},
                        "dst": {"type": "string", "description": "exists 的终点。"},
                        "as_of": {"type": "string", "description": "timeline 的比较日，YYYY-MM-DD。默认 2026-12-18。"},
                    },
                    "required": ["op"],
                },
            },
        },
    ]


def dispatch(tool: str, args: dict | None) -> dict:
    started = time.perf_counter()
    args = args if isinstance(args, dict) else {}
    func = _FUNCS.get(tool)
    if func is None:
        return {
            "ok": False,
            "error_type": "exec_error",
            "latency_ms": int((time.perf_counter() - started) * 1000),
            "content": messages.fail_block(
                "工具", f"没有名为 {tool} 的工具。", "只注册了两个工具。",
                ["改用 search_regulation 或 query_graph"],
            ),
        }
    try:
        payload = func(args)
    except Exception as exc:
        payload = {
            "ok": False,
            "error_type": "exec_error",
            "content": messages.fail_block(
                "工具", f"{tool} 抛出了未处理的异常。", f"{type(exc).__name__}: {exc}",
                ["不要把异常当成空结果", "换一组参数或说明这次调用失败"],
            ),
        }
    payload["latency_ms"] = int((time.perf_counter() - started) * 1000)
    payload.setdefault("ok", False)
    payload.setdefault("error_type", None if payload["ok"] else "exec_error")
    payload.setdefault("content", "")
    return payload
