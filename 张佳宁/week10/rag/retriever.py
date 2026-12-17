"""阶段 3：元数据过滤 + 语义/TF-IDF 与关键词双路召回 + RRF 多路融合。"""

import json
import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

from config import CHUNKS_FILE, INDEX_DIR, LOCAL_EMBEDDING_MODEL

try:
    from sentence_transformers import SentenceTransformer

    _HAS_ST = True
except ImportError:
    _HAS_ST = False

try:
    import torch
    from transformers import AutoModel, AutoTokenizer

    _HAS_HF = True
except ImportError:
    _HAS_HF = False


class _HFBgeEmbedder:
    """不依赖 sentence-transformers，直接用 torch + transformers 加载本地 BGE 向量模型。"""

    def __init__(self, model_path: str):
        self.device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModel.from_pretrained(model_path).to(self.device)
        self.model.eval()

    def encode(self, texts: list[str], normalize_embeddings: bool = True, show_progress_bar: bool = False) -> np.ndarray:
        vecs = []
        bs = 32
        with torch.no_grad():
            for i in range(0, len(texts), bs):
                batch = texts[i : i + bs]
                enc = self.tokenizer(
                    batch, padding=True, truncation=True, max_length=512, return_tensors="pt"
                ).to(self.device)
                out = self.model(**enc)
                emb = out.last_hidden_state[:, 0]  # BGE 使用 [CLS] 池化
                if normalize_embeddings:
                    emb = torch.nn.functional.normalize(emb, p=2, dim=1)
                vecs.append(emb.cpu().numpy())
        return np.vstack(vecs).astype(np.float32)


def tokenize_zh(text: str) -> list[str]:
    """中文双字切分（2-gram + 单字）与英文/数字词元提取，无额外分词依赖。"""
    tokens: list[str] = []
    lowered = (text or "").lower()
    for seg in re.findall(r"[\u4e00-\u9fa5]+|[a-z0-9_%％.-]+", lowered):
        if re.match(r"^[\u4e00-\u9fa5]+$", seg):
            tokens.extend(list(seg))
            if len(seg) >= 2:
                tokens.extend(seg[i : i + 2] for i in range(len(seg) - 1))
        else:
            tokens.append(seg)
    return tokens


class HybridRRFRetriever:
    """本地双路召回（Dense / TF-IDF + 关键词词法）与 RRF 融合检索器。"""

    def __init__(
        self,
        chunks_path: Path = CHUNKS_FILE,
        emb_model_name: str = LOCAL_EMBEDDING_MODEL,
        rrf_k: int = 60,
    ):
        self.chunks_path = chunks_path
        self.chunks: list[dict] = (
            json.loads(chunks_path.read_text(encoding="utf-8")) if chunks_path.exists() else []
        )
        self.rrf_k = rrf_k
        self.doc_embeddings: np.ndarray | None = None
        self.st_model = None
        self._doc_tokens: list[list[str]] = []
        self._doc_counters: list[Counter] = []
        self._idf: dict[str, float] = {}

        if not self.chunks:
            return

        self._doc_tokens = [
            tokenize_zh(f"{c.get('title', '')} {c.get('text', '')}") for c in self.chunks
        ]
        self._doc_counters = [Counter(toks) for toks in self._doc_tokens]
        n_docs = len(self.chunks)
        df = Counter(term for cnt in self._doc_counters for term in cnt)
        self._idf = {term: math.log((n_docs + 1) / (freq + 1)) + 1.0 for term, freq in df.items()}

        emb_cache = INDEX_DIR / "chunk_embeddings.npz"
        if _HAS_ST or (_HAS_HF and Path(emb_model_name).is_dir()):
            try:
                self.st_model = (
                    SentenceTransformer(emb_model_name)
                    if _HAS_ST
                    else _HFBgeEmbedder(emb_model_name)
                )
                if emb_cache.exists():
                    cached = np.load(emb_cache, allow_pickle=True)
                    if list(cached["chunk_ids"]) == [c["chunk_id"] for c in self.chunks]:
                        self.doc_embeddings = cached["embeddings"]
                if self.doc_embeddings is None:
                    vecs = self.st_model.encode(
                        [c["text"] for c in self.chunks],
                        normalize_embeddings=True,
                        show_progress_bar=False,
                    )
                    self.doc_embeddings = np.asarray(vecs, dtype=np.float32)
                    np.savez(
                        emb_cache,
                        chunk_ids=np.array([c["chunk_id"] for c in self.chunks]),
                        embeddings=self.doc_embeddings,
                    )
            except Exception:
                self.st_model, self.doc_embeddings = None, None

    def _dense_or_tfidf_ranking(self, query: str, candidates: list[int]) -> list[int]:
        if self.st_model is not None and self.doc_embeddings is not None:
            q_vec = np.asarray(
                self.st_model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0],
                dtype=np.float32,
            )
            sims = self.doc_embeddings[candidates] @ q_vec
            return [candidates[i] for i in np.argsort(-sims)]

        q_cnt = Counter(tokenize_zh(query))
        q_w = {t: (1.0 + math.log(c)) * self._idf.get(t, 1.0) for t, c in q_cnt.items()}
        q_norm = math.sqrt(sum(w * w for w in q_w.values())) or 1.0
        scored: list[tuple[float, int]] = []
        for idx in candidates:
            dot, d_sq = 0.0, 0.0
            for t, c in self._doc_counters[idx].items():
                w = (1.0 + math.log(c)) * self._idf.get(t, 1.0)
                d_sq += w * w
                if t in q_w:
                    dot += w * q_w[t]
            scored.append((dot / (q_norm * (math.sqrt(d_sq) or 1.0)), idx))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [idx for _, idx in scored]

    def _keyword_ranking(self, query: str, candidates: list[int]) -> list[int]:
        q_terms = set(tokenize_zh(query))
        q_lower = query.strip().lower()
        scored: list[tuple[float, int]] = []
        for idx in candidates:
            d_cnt = self._doc_counters[idx]
            score = sum(d_cnt[t] * self._idf.get(t, 1.0) for t in q_terms if t in d_cnt)
            if q_lower and q_lower in self.chunks[idx]["text"].lower():
                score += 5.0
            scored.append((score, idx))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [idx for _, idx in scored]

    def search(
        self,
        query: str,
        top_k: int = 8,
        only_active: bool = True,
        rrf_k: int | None = None,
    ) -> list[dict]:
        """执行状态过滤 + 双路召回 + RRF 融合排序，返回命中词与双路排名明细。"""
        k_val = int(rrf_k) if rrf_k is not None else self.rrf_k
        candidates = [
            i
            for i, c in enumerate(self.chunks)
            if not only_active or c.get("status", "ACTIVE") == "ACTIVE"
        ]
        if not candidates:
            return []

        dense_order = self._dense_or_tfidf_ranking(query, candidates)
        kw_order = self._keyword_ranking(query, candidates)
        dense_rank = {idx: r for r, idx in enumerate(dense_order, start=1)}
        kw_rank = {idx: r for r, idx in enumerate(kw_order, start=1)}

        rrf = {
            idx: (1.0 / (k_val + dense_rank[idx])) + (1.0 / (k_val + kw_rank[idx]))
            for idx in candidates
        }

        q_terms = sorted(
            {t for t in tokenize_zh(query) if len(t) >= 2 or t.isdigit()},
            key=len,
            reverse=True,
        )
        fused = sorted(candidates, key=lambda i: rrf[i], reverse=True)[:top_k]
        out = []
        for i in fused:
            chunk = self.chunks[i]
            text_lower = chunk["text"].lower()
            matched = [t for t in q_terms if t in text_lower][:18]
            out.append(
                {
                    "chunk_id": chunk["chunk_id"],
                    "title": chunk["title"],
                    "section": chunk.get("section", ""),
                    "status": chunk.get("status", "ACTIVE"),
                    "doc_route": chunk.get("doc_route", "TEXT_NATIVE"),
                    "source_url": chunk.get("source_url", ""),
                    "rrf_score": round(rrf[i], 6),
                    "dense_rank": dense_rank[i],
                    "keyword_rank": kw_rank[i],
                    "matched_terms": matched,
                    "raw_text": chunk.get("raw_text", chunk["text"]),
                    "text": chunk["text"],
                }
            )
        return out
