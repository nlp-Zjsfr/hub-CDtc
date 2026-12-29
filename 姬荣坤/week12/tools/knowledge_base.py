#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""本地课件知识库工具：BM25 + BiEncoder 两路召回。

对外只暴露一个 Function Calling 工具 ``search_knowledge``：

* ``mode="search"``：BM25 与本地 Qwen3-Embedding-0.6B 各召回 top10，
  然后用 RRF 融合，返回最终 top10（或调用方指定的更小 top_k）；
* ``mode="slide"`` ：直接读取第 N 页整页资料；
* ``mode="outline"``：返回整份课件的目录（页码 + 标题）。

向量模型由用户指定：D:\\deeplearning\\week10\\homework\\qianwen。
构建索引时把每页 content 编码成向量；每次检索时用**同一个模型**编码问题，
与文档向量做归一化点积（余弦相似度）。BM25 使用中文 1/2/3 字 n-gram +
英文单词，标题加权。两路分数不可直接比较，所以用 Reciprocal Rank Fusion
（RRF，k=60）按名次融合。
"""

from __future__ import annotations

import json
import math
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from rag.embedder import (  # noqa: E402
    EmbeddingError,
    corpus_sha256,
    get_embedder,
    load_corpus_embeddings,
)
from rag.config import DEFAULT_INDEX_PATH  # noqa: E402
from rag.tokenizer import (  # noqa: E402
    document_terms,
    meaningful_query_terms,
    query_terms,
)

TOOL_NAME = "search_knowledge"
MAX_TOP_K = 10
DEFAULT_TOP_K = 10
RECALL_PER_ROUTE = 10
RRF_K = 60


KNOWLEDGE_SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "检索《记忆与技能》课件的本地图文知识库。"
            "mode=search 使用 BM25 + BiEncoder（Qwen3-Embedding）混合检索："
            "两路各召回 top10，再按 RRF 融合返回最终 top10；"
            "mode=slide 直接读某一页完整内容（含表格、讲者备注和图片画面说明）；"
            "mode=outline 查看全部页码与标题。"
            "回答必须基于返回的课件内容，并在结论后标注（第X页）。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "检索词/问题片段，尽量使用课件中的术语；mode=search 时使用。",
                },
                "slide": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 9999,
                    "description": "直接读取的页码；mode=slide 时使用。",
                },
                "mode": {
                    "type": "string",
                    "enum": ["search", "slide", "outline"],
                    "description": "search=混合检索；slide=读整页；outline=看目录。",
                },
                "top_k": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_TOP_K,
                    "description": (
                        "最终返回页数，默认 10；每一路始终先召回 top10，再融合截断。"
                    ),
                },
            },
        },
    },
}


def _clamp_int(value: Any, low: int, high: int, default: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        number = default
    return max(low, min(high, number))


class KnowledgeBase:
    """加载 index.json、embeddings.npy，并维护 BM25 与向量检索。"""

    k1 = 1.5
    b = 0.75

    def __init__(self, index_path: Path, payload: dict[str, Any]):
        self.index_path = Path(index_path)
        self.meta: dict[str, Any] = dict(payload.get("meta") or {})
        self.chunks: list[dict[str, Any]] = list(payload.get("chunks") or [])
        self.by_slide = {
            int(chunk["slide"]): chunk for chunk in self.chunks if "slide" in chunk
        }
        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self._doc_len: list[int] = []
        self._avgdl = 1.0

        # BiEncoder 索引状态。
        self.embeddings: np.ndarray | None = None
        self.embedding_meta: dict[str, Any] = {}
        self.biencoder_enabled = False
        self.biencoder_error = ""
        self._embedder = None
        self._dense_lock = threading.RLock()

        self._build()
        self._load_biencoder()

    # ── BM25 索引 ───────────────────────────────────────────────────────────
    def _build(self) -> None:
        for doc_index, chunk in enumerate(self.chunks):
            counts: Counter[str] = Counter()
            # 标题权重 3；章节权重 2；正文/表格/备注/图片说明权重 1。
            for token, tf in document_terms(chunk.get("title", "")).items():
                counts[token] += tf * 3
            for token, tf in document_terms(chunk.get("section", "")).items():
                counts[token] += tf * 2
            body = chunk.get("body") or chunk.get("content") or ""
            counts.update(document_terms(body))
            doc_len = sum(counts.values())
            self._doc_len.append(doc_len)
            for token, tf in counts.items():
                self._postings[token].append((doc_index, tf))
        total = sum(self._doc_len)
        self._avgdl = (total / len(self._doc_len)) if self._doc_len else 1.0

    def _idf(self, token: str) -> float:
        docs = self._postings.get(token)
        if not docs:
            return 0.0
        n = len(self.chunks)
        df = len(docs)
        # BM25 的平滑 IDF；中文 n-gram 里高频单字不会获得负数权重。
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    # ── BiEncoder 索引 ─────────────────────────────────────────────────────
    def _load_biencoder(self) -> None:
        if not self.meta.get("biencoder"):
            self.biencoder_error = "当前索引没有 BiEncoder 向量（请运行 ingest.py 生成）。"
            return
        embeddings_path = self.index_path.parent / "embeddings.npy"
        meta_path = self.index_path.parent / "embedding_meta.json"
        try:
            vectors, embedding_meta = load_corpus_embeddings(
                embeddings_path=embeddings_path,
                meta_path=meta_path,
            )
        except Exception as exc:
            self.biencoder_error = f"{type(exc).__name__}: {exc}"
            return
        if vectors.shape[0] != len(self.chunks):
            self.biencoder_error = (
                f"向量数量 {vectors.shape[0]} 与 chunks 数量 {len(self.chunks)} 不一致；"
                "请重新运行 python rag/ingest.py。"
            )
            return
        current_hash = corpus_sha256(self.chunks)
        stored_hash = str(embedding_meta.get("corpus_sha256") or "")
        if stored_hash != current_hash:
            self.biencoder_error = (
                "embeddings.npy 与当前 index.json 的页面内容不一致（corpus_sha256 不同）；"
                "请重新运行 python rag/ingest.py。"
            )
            return
        self.embeddings = vectors
        self.embedding_meta = embedding_meta
        self.biencoder_enabled = True

    def _ensure_embedder(self):
        if self._embedder is not None:
            return self._embedder
        model_path = self.embedding_meta.get("model_path") or self.meta.get(
            "biencoder", {}
        ).get("model_path")
        if not model_path:
            raise EmbeddingError("embedding_meta.json 缺少 model_path。")
        self._embedder = get_embedder(model_path, device=None)
        return self._embedder

    def warmup_biencoder(self) -> bool:
        """提前加载本地向量模型，避免第一次提问等待模型初始化。"""
        if not self.biencoder_enabled:
            return False
        with self._dense_lock:
            self._ensure_embedder()
        return True

    def _bm25_ranked(self, query: str, depth: int) -> tuple[list[dict[str, Any]], float]:
        started = time.time()
        counts = query_terms(query, expand=True)
        if not counts:
            return [], (time.time() - started) * 1000

        scores: dict[int, float] = defaultdict(float)
        for token, query_tf in counts.items():
            docs = self._postings.get(token)
            if not docs:
                continue
            idf = self._idf(token)
            if idf <= 0:
                continue
            for doc_index, tf in docs:
                norm = self.k1 * (
                    1 - self.b + self.b * self._doc_len[doc_index] / self._avgdl
                )
                scores[doc_index] += (
                    query_tf * idf * (tf * (self.k1 + 1)) / (tf + norm)
                )

        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        route: list[dict[str, Any]] = []
        for doc_index, score in ranked:
            if score <= 0:
                continue
            route.append({
                "doc_index": doc_index,
                "rank": len(route) + 1,
                "score": float(score),
            })
            if len(route) >= depth:
                break
        return route, (time.time() - started) * 1000

    def _dense_ranked(self, query: str, depth: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        started = time.time()
        info: dict[str, Any] = {
            "available": bool(self.biencoder_enabled),
            "model_name": self.embedding_meta.get("model_name")
            or self.meta.get("biencoder", {}).get("model_name", ""),
            "model_path": self.embedding_meta.get("model_path")
            or self.meta.get("biencoder", {}).get("model_path", ""),
            "query_ms": 0.0,
        }
        if not self.biencoder_enabled or self.embeddings is None:
            info["error"] = self.biencoder_error or "BiEncoder 未启用"
            return [], info
        if depth <= 0:
            return [], info
        try:
            with self._dense_lock:
                embedder = self._ensure_embedder()
                query_vector = embedder.encode_query(query)
            # embeddings 与 query_vector 都已 L2 归一化，点积即余弦相似度。
            similarities = self.embeddings @ query_vector.astype(np.float32, copy=False)
            # 稳定排序：同分时按页码/chunk 顺序；argsort 默认稳定。
            order = np.argsort(-similarities, kind="stable")[:depth]
            route = [
                {
                    "doc_index": int(doc_index),
                    "rank": rank,
                    "score": float(similarities[doc_index]),
                }
                for rank, doc_index in enumerate(order, start=1)
            ]
            info["query_ms"] = round((time.time() - started) * 1000, 2)
            return route, info
        except Exception as exc:
            info["query_ms"] = round((time.time() - started) * 1000, 2)
            info["available"] = False
            info["error"] = f"{type(exc).__name__}: {exc}"
            return [], info

    # ── 结果组织 ────────────────────────────────────────────────────────────
    def _snippet(self, chunk: dict[str, Any], terms: list[str], max_len: int = 260) -> str:
        text = re.sub(
            r"\s+", " ",
            str(chunk.get("body") or chunk.get("content") or ""),
        ).strip()
        if not text:
            return ""
        pieces = re.split(r"(?<=[。！？；;!?])|\n+", text)
        multi_terms = [term for term in terms if len(term) >= 2][:16]
        best = pieces[0] if pieces else text
        best_score = -1
        if multi_terms:
            lowered = [piece.lower() for piece in pieces]
            for piece, line in zip(pieces, lowered):
                score = sum(len(term) for term in multi_terms if term in line)
                if score > best_score:
                    best_score = score
                    best = piece
        best = best.strip(" \t-—·")
        if len(best) > max_len:
            best = best[:max_len].rstrip() + "…"
        return best

    def _image_url(self, chunk: dict[str, Any]) -> str:
        image_file = chunk.get("image_file") or f"slide-{int(chunk.get('slide', 0)):02d}.png"
        return f"/media/slides/{image_file}"

    def _matched_terms(
        self,
        chunk: dict[str, Any],
        query_counts: Counter[str],
    ) -> list[str]:
        chunk_terms = set(document_terms(
            " ".join([
                str(chunk.get("title", "")),
                str(chunk.get("section", "")),
                str(chunk.get("body") or chunk.get("content") or ""),
            ])
        ))
        matched = sorted(
            set(query_counts) & chunk_terms,
            key=lambda term: (self._idf(term), len(term)),
            reverse=True,
        )
        # 展示词优先长词，避免一屏都是单字。
        return [term for term in matched if len(term) >= 2][:8] or matched[:8]

    def _result(
        self,
        chunk: dict[str, Any],
        *,
        score: float,
        matched: list[str],
        fusion: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        slide = int(chunk.get("slide", 0))
        content = str(chunk.get("content") or chunk.get("body") or "")
        result = {
            "slide": slide,
            "title": chunk.get("title", ""),
            "section": chunk.get("section", ""),
            "score": round(float(score), 6),
            "rrf_score": round(float(score), 6),
            "matched_terms": matched,
            "snippet": self._snippet(chunk, matched),
            "content": content,
            "notes": chunk.get("notes", ""),
            "image_caption": chunk.get("image_caption", ""),
            "image_url": self._image_url(chunk),
            "has_visual": bool(chunk.get("has_visual")),
            "has_table": bool(chunk.get("has_table")),
            "content_chars": len(content),
        }
        if fusion:
            result.update({
                "found_by": fusion.get("found_by", []),
                "bm25_rank": fusion.get("bm25_rank"),
                "bm25_score": fusion.get("bm25_score"),
                "biencoder_rank": fusion.get("biencoder_rank"),
                "biencoder_score": fusion.get("biencoder_score"),
            })
        return result

    def _route_summary(self, route: list[dict[str, Any]]) -> list[dict[str, Any]]:
        summary = []
        for item in route:
            chunk = self.chunks[item["doc_index"]]
            summary.append({
                "slide": int(chunk.get("slide", 0)),
                "title": chunk.get("title", ""),
                "rank": item["rank"],
                "score": round(float(item["score"]), 4),
            })
        return summary

    # ── 混合检索 ────────────────────────────────────────────────────────────
    def search(self, query: str, top_k: int = DEFAULT_TOP_K) -> dict[str, Any]:
        query = str(query or "").strip()
        top_k = _clamp_int(top_k, 1, MAX_TOP_K, DEFAULT_TOP_K)
        depth = RECALL_PER_ROUTE

        bm25_route, bm25_ms = self._bm25_ranked(query, depth)
        dense_route, dense_info = self._dense_ranked(query, depth)

        bm25_by_doc = {item["doc_index"]: item for item in bm25_route}
        dense_by_doc = {item["doc_index"]: item for item in dense_route}
        query_counts = query_terms(query, expand=False)
        fused: list[dict[str, Any]] = []

        for doc_index in set(bm25_by_doc) | set(dense_by_doc):
            bm25_item = bm25_by_doc.get(doc_index)
            dense_item = dense_by_doc.get(doc_index)
            rrf_score = 0.0
            found_by = []
            if bm25_item:
                rrf_score += 1.0 / (RRF_K + bm25_item["rank"])
                found_by.append("bm25")
            if dense_item:
                rrf_score += 1.0 / (RRF_K + dense_item["rank"])
                found_by.append("biencoder")
            fused.append({
                "doc_index": doc_index,
                "rrf_score": rrf_score,
                "found_by": found_by,
                "bm25_rank": bm25_item["rank"] if bm25_item else None,
                "bm25_score": bm25_item["score"] if bm25_item else None,
                "biencoder_rank": dense_item["rank"] if dense_item else None,
                "biencoder_score": dense_item["score"] if dense_item else None,
            })

        fused.sort(
            key=lambda item: (
                -item["rrf_score"],
                min(
                    item["bm25_rank"] if item["bm25_rank"] is not None else 999,
                    item["biencoder_rank"] if item["biencoder_rank"] is not None else 999,
                ),
                item["doc_index"],
            )
        )
        fused = fused[:top_k]

        results = []
        for item in fused:
            chunk = self.chunks[item["doc_index"]]
            results.append(self._result(
                chunk,
                score=item["rrf_score"],
                matched=self._matched_terms(chunk, query_counts),
                fusion={
                    "found_by": item["found_by"],
                    "bm25_rank": item["bm25_rank"],
                    "bm25_score": (
                        round(item["bm25_score"], 4)
                        if item["bm25_score"] is not None else None
                    ),
                    "biencoder_rank": item["biencoder_rank"],
                    "biencoder_score": (
                        round(item["biencoder_score"], 4)
                        if item["biencoder_score"] is not None else None
                    ),
                },
            ))

        routes = {
            "bm25": self._route_summary(bm25_route),
            "biencoder": self._route_summary(dense_route),
        }
        base = {
            "ok": True,
            "tool": TOOL_NAME,
            "mode": "search",
            "query": query,
            "count": len(results),
            "total_slides": len(self.chunks),
            "retrieval": (
                "bm25+biencoder" if dense_info.get("available") else "bm25"
            ),
            "recall_per_route": depth,
            "fusion": {
                "method": "rrf",
                "k": RRF_K,
                "candidate_count": len(set(bm25_by_doc) | set(dense_by_doc)),
                "bm25_candidates": len(bm25_route),
                "biencoder_candidates": len(dense_route),
            },
            "routes": routes,
            "bm25": {
                "top_k": depth,
                "elapsed_ms": round(bm25_ms, 2),
                "candidates": len(bm25_route),
            },
            "biencoder": {
                "top_k": depth,
                "query_ms": dense_info.get("query_ms", 0.0),
                "candidates": len(dense_route),
                "available": bool(dense_info.get("available")),
                "model_name": dense_info.get("model_name", ""),
                "model_path": dense_info.get("model_path", ""),
                "error": dense_info.get("error", ""),
                "lazy_loaded": self._embedder is not None,
            },
            "matched_query_terms": meaningful_query_terms(query, expand=False),
            "results": results,
        }
        if not results:
            if query_counts or dense_route:
                base["hint"] = "没有命中。可以换一个短关键词，或用 mode=outline 看目录后按页读取。"
            else:
                base["hint"] = (
                    "查询里没有可检索的词，且向量检索也没有结果。"
                    "可以换关键词，或使用 mode=outline / mode=slide。"
                )
        if dense_info.get("error"):
            base["warning"] = (
                "BiEncoder 不可用，本次只返回 BM25 结果："
                + str(dense_info.get("error"))
            )
        return base

    # ── 其他模式 ────────────────────────────────────────────────────────────
    def get_slide(self, slide: int) -> dict[str, Any]:
        slide = int(slide)
        chunk = self.by_slide.get(slide)
        if chunk is None:
            return {
                "ok": False,
                "tool": TOOL_NAME,
                "mode": "slide",
                "error": f"没有第 {slide} 页；课件共 {len(self.chunks)} 页。",
            }
        content = str(chunk.get("content") or chunk.get("body") or "")
        return {
            "ok": True,
            "tool": TOOL_NAME,
            "mode": "slide",
            "slide": slide,
            "total_slides": len(self.chunks),
            "result": {
                "slide": slide,
                "title": chunk.get("title", ""),
                "section": chunk.get("section", ""),
                "score": None,
                "rrf_score": None,
                "matched_terms": [],
                "snippet": self._snippet(chunk, [], 360),
                "content": content,
                "notes": chunk.get("notes", ""),
                "image_caption": chunk.get("image_caption", ""),
                "image_url": self._image_url(chunk),
                "has_visual": bool(chunk.get("has_visual")),
                "has_table": bool(chunk.get("has_table")),
                "content_chars": len(content),
            },
        }

    def outline(self) -> dict[str, Any]:
        return {
            "ok": True,
            "tool": TOOL_NAME,
            "mode": "outline",
            "total_slides": len(self.chunks),
            "outline": [
                {
                    "slide": int(chunk.get("slide", 0)),
                    "title": chunk.get("title", ""),
                    "section": chunk.get("section", ""),
                }
                for chunk in self.chunks
            ],
        }


# ── 磁盘加载（索引/向量更新后无需重启服务）──────────────────────────────
_CACHE_LOCK = threading.RLock()
_CACHE: dict[str, Any] = {
    "path": "",
    "mtime_ns": -1,
    "size": -1,
    "emb_mtime_ns": -1,
    "kb": None,
}


def _load_kb(index_path: str | Path | None = None) -> KnowledgeBase:
    path = Path(index_path or DEFAULT_INDEX_PATH)
    if not path.exists():
        raise FileNotFoundError(f"找不到知识库索引：{path}。请先运行 python rag/ingest.py。")
    stat = path.stat()
    embedding_path = path.parent / "embeddings.npy"
    emb_mtime_ns = embedding_path.stat().st_mtime_ns if embedding_path.exists() else -1
    with _CACHE_LOCK:
        if (
            _CACHE["path"] == str(path)
            and _CACHE["mtime_ns"] == stat.st_mtime_ns
            and _CACHE["size"] == stat.st_size
            and _CACHE["emb_mtime_ns"] == emb_mtime_ns
            and _CACHE["kb"] is not None
        ):
            return _CACHE["kb"]
        payload = json.loads(path.read_text(encoding="utf-8"))
        kb = KnowledgeBase(path, payload)
        _CACHE.update(
            path=str(path),
            mtime_ns=stat.st_mtime_ns,
            size=stat.st_size,
            emb_mtime_ns=emb_mtime_ns,
            kb=kb,
        )
        return kb


def get_kb(index_path: str | Path | None = None) -> KnowledgeBase:
    return _load_kb(index_path)


def get_meta(index_path: str | Path | None = None) -> dict[str, Any]:
    """供 /api/meta 获取知识库概况。"""
    kb = _load_kb(index_path)
    return {
        "ok": True,
        "slides": len(kb.chunks),
        **kb.meta,
        "biencoder_ready": kb.biencoder_enabled,
        "biencoder_error": kb.biencoder_error,
        "biencoder_loaded": kb._embedder is not None,
        "embedding_model": kb.embedding_meta.get("model_name", ""),
        "embedding_dimension": kb.embedding_meta.get("dimension", 0),
    }


def warmup_biencoder(index_path: str | Path | None = None) -> bool:
    """模块级入口：供 web_app 启动时后台预热向量模型。"""
    return _load_kb(index_path).warmup_biencoder()


def search_knowledge(
    query: str = "",
    slide: int | None = None,
    mode: str = "",
    top_k: int = DEFAULT_TOP_K,
    index_path: str | Path | None = None,
) -> dict[str, Any]:
    """唯一工具的入口。永远返回 dict，不向 agent 抛异常。"""
    started = time.time()
    try:
        kb = _load_kb(index_path)
        mode = str(mode or "").strip().lower()
        if not mode:
            mode = "slide" if slide is not None else "search"
        if mode in {"auto", "read"}:
            mode = "slide" if slide is not None else "search"
        if mode == "outline":
            result = kb.outline()
        elif mode == "slide":
            if slide is None:
                raise ValueError("mode=slide 需要提供 slide 页码。")
            slide_number = int(slide)
            if slide_number < 1 or slide_number > len(kb.chunks):
                raise ValueError(f"页码 {slide_number} 超出范围；课件共 {len(kb.chunks)} 页。")
            result = kb.get_slide(slide_number)
        elif mode == "search":
            if not str(query or "").strip():
                raise ValueError("mode=search 需要提供 query 检索词。")
            result = kb.search(query, top_k=top_k)
        else:
            result = {
                "ok": False,
                "tool": TOOL_NAME,
                "mode": mode,
                "error": f"未知 mode={mode!r}；只支持 search / slide / outline。",
            }
        result["query"] = str(query or "") if mode == "search" else ""
        result["effective_args"] = {
            "mode": mode,
            "slide": slide,
            "top_k": _clamp_int(top_k, 1, MAX_TOP_K, DEFAULT_TOP_K),
        }
        result["elapsed_ms"] = round((time.time() - started) * 1000, 2)
        return result
    except Exception as exc:
        return {
            "ok": False,
            "tool": TOOL_NAME,
            "error": f"{type(exc).__name__}: {exc}",
            "elapsed_ms": round((time.time() - started) * 1000, 2),
        }


def _main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="课件知识库混合检索自检")
    parser.add_argument("query", nargs="*", help="检索词")
    parser.add_argument("--slide", type=int, default=None)
    parser.add_argument("--mode", default="", choices=["", "search", "slide", "outline"])
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--index", default=None)
    args = parser.parse_args()
    query = " ".join(args.query).strip()
    result = search_knowledge(
        query=query,
        slide=args.slide,
        mode=args.mode,
        top_k=args.top_k,
        index_path=args.index,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(_main())
