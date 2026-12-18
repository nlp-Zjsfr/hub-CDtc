"""单点事实：在监管原文里检索段落。"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from tools import messages

ROOT = Path(__file__).resolve().parents[1]
CHUNKS = ROOT / "data" / "reg" / "chunks.json"
_LOCK = threading.Lock()
_RETRIEVER = None


def get_retriever():
    global _RETRIEVER
    if _RETRIEVER is None:
        from knowledge.retrieve import Retriever
        chunks = json.loads(CHUNKS.read_text(encoding="utf-8"))
        _RETRIEVER = Retriever(chunks)
    return _RETRIEVER


def search_regulation(args: dict) -> dict:
    started = time.perf_counter()
    query = (args.get("query") or "").strip()
    if not query:
        return {
            "ok": False,
            "error_type": "exec_error",
            "content": messages.fail_block(
                "检索", "query 是空的。", "没有查询词就无法检索。",
                ["传入英文关键词，例如 credit conversion factor", "中文术语也可以，工具会补上 PD、CCF、expected shortfall 这类词"],
            ),
        }
    mode = args.get("mode") or "hybrid"
    if mode not in {"vector", "bm25", "hybrid"}:
        mode = "hybrid"
    top_k = args.get("top_k") or 5
    try:
        top_k = max(1, min(int(top_k), 5))
    except (TypeError, ValueError):
        top_k = 5
    regulator = (args.get("regulator") or "").strip()
    family = (args.get("family") or "").strip()
    include_scheduled = bool(args.get("include_scheduled"))
    as_of = (args.get("as_of") or "2026-12-18").strip()
    try:
        with _LOCK:
            hits = get_retriever().search(
                query,
                top_k=top_k,
                mode=mode,
                regulator=regulator,
                family=family,
                include_scheduled=include_scheduled,
                as_of=as_of,
            )
    except FileNotFoundError as exc:
        return {
            "ok": False,
            "error_type": "exec_error",
            "latency_ms": int((time.perf_counter() - started) * 1000),
            "content": messages.fail_block(
                "检索", "索引文件不存在。", str(exc),
                ["在 week10 目录运行 python knowledge/build.py"],
            ),
        }
    ms = int((time.perf_counter() - started) * 1000)
    if not hits:
        return {
            "ok": True,
            "error_type": "empty",
            "latency_ms": ms,
            "content": messages.empty_block(
                "检索", f"与「{query}」对应的段落",
                ["查询词没有落到英文术语上", "family 或 regulator 把范围滤空了", "尚未生效的版本默认不进检索"],
                ["改用 PD、LGD、CCF、expected shortfall、credit conversion factor 这类词", "问尚未生效版本时把 include_scheduled 设为 true", "关系、全集、有没有某条边改用 query_graph"],
            ),
        }
    lines = []
    for i, hit in enumerate(hits, start=1):
        text = " ".join(hit["text"].split())
        if len(text) > 700:
            text = text[:700] + "…"
        lines.append(
            f"{i}. [{hit['source_id']} {hit['para_id']}] {hit['heading']}\n"
            f"   生效 {hit['inforce']}  {hit['url']}\n"
            f"   {text}"
        )
    rewritten = hits[0].get("rewritten_query") or query
    return {
        "ok": True,
        "error_type": None,
        "latency_ms": ms,
        "data": hits,
        "content": messages.ok_block(
            "检索",
            f"{mode} 返回 {len(hits)} 段。向量路是 Qwen3-Embedding + FAISS IndexFlatIP，关键词路是 BM25，hybrid 用 RRF。",
            [f"改写后的查询：{rewritten}", *lines],
            "BIS / OSFI 已下载章节。数字只引用上面出现过的原文。",
        ),
    }
