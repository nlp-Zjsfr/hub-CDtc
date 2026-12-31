"""复用整理自 Week 10：双路召回（本地 BGE 向量 / TF-IDF + 关键词）+ RRF 融合检索器。"""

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
    """直接使用 torch + transformers 加载本地 BGE 向量模型，自动启用 MPS / CUDA。"""

    def __init__(self, model_path: str):
        self.device = (
            "mps"
            if torch.backends.mps.is_available()
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModel.from_pretrained(model_path).to(self.device)
        self.model.eval()

    def encode(self, texts: list[str], normalize_embeddings: bool = True, show_progress_bar: bool = False) -> np.ndarray:
        vecs = []
        with torch.no_grad():
            for i in range(0, len(texts), 32):
                enc = self.tokenizer(
                    texts[i : i + 32], padding=True, truncation=True, max_length=512, return_tensors="pt"
                ).to(self.device)
                emb = self.model(**enc).last_hidden_state[:, 0]
                if normalize_embeddings:
                    emb = torch.nn.functional.normalize(emb, p=2, dim=1)
                vecs.append(emb.cpu().numpy())
        return np.vstack(vecs).astype(np.float32)


def tokenize_zh(text: str) -> list[str]:
    tokens: list[str] = []
    for seg in re.findall(r"[\u4e00-\u9fa5]+|[a-z0-9_%％.-]+", (text or "").lower()):
        if re.match(r"^[\u4e00-\u9fa5]+$", seg):
            tokens.extend(list(seg))
            if len(seg) >= 2:
                tokens.extend(seg[i : i + 2] for i in range(len(seg) - 1))
        else:
            tokens.append(seg)
    return tokens


class HybridRRFRetriever:
    """个人复习知识库双路召回 + RRF 融合检索器（支持动态 reload 新入库路径）。"""

    def __init__(
        self,
        chunks_path: Path = CHUNKS_FILE,
        emb_model_name: str = LOCAL_EMBEDDING_MODEL,
        rrf_k: int = 60,
    ):
        self.chunks_path = chunks_path
        self.emb_model_name = emb_model_name
        self.rrf_k = rrf_k
        self.st_model = None
        self.chunks: list[dict] = []
        self.doc_embeddings: np.ndarray | None = None
        self._doc_counters: list[Counter] = []
        self._idf: dict[str, float] = {}
        self.reload()

    def reload(self) -> None:
        self.chunks = (
            json.loads(self.chunks_path.read_text(encoding="utf-8"))
            if self.chunks_path.exists()
            else []
        )
        self.doc_embeddings = None
        self._doc_counters = []
        self._idf = {}
        if not self.chunks:
            return

        doc_tokens = [tokenize_zh(f"{c.get('title', '')} {c.get('text', '')}") for c in self.chunks]
        self._doc_counters = [Counter(t) for t in doc_tokens]
        n_docs = len(self.chunks)
        df = Counter(term for cnt in self._doc_counters for term in cnt)
        self._idf = {term: math.log((n_docs + 1) / (freq + 1)) + 1.0 for term, freq in df.items()}

        emb_cache = INDEX_DIR / "chunk_embeddings.npz"
        if _HAS_ST or (_HAS_HF and Path(self.emb_model_name).is_dir()):
            try:
                if self.st_model is None:
                    self.st_model = (
                        SentenceTransformer(self.emb_model_name)
                        if _HAS_ST
                        else _HFBgeEmbedder(self.emb_model_name)
                    )
                chunk_ids = [c["chunk_id"] for c in self.chunks]
                if emb_cache.exists():
                    cached = np.load(emb_cache, allow_pickle=True)
                    if list(cached["chunk_ids"]) == chunk_ids:
                        self.doc_embeddings = cached["embeddings"]
                if self.doc_embeddings is None:
                    vecs = self.st_model.encode([c["text"] for c in self.chunks], normalize_embeddings=True)
                    self.doc_embeddings = np.asarray(vecs, dtype=np.float32)
                    np.savez(emb_cache, chunk_ids=np.array(chunk_ids), embeddings=self.doc_embeddings)
            except Exception:
                self.doc_embeddings = None

    def _dense_or_tfidf_ranking(self, query: str, candidates: list[int]) -> list[int]:
        if self.st_model is not None and self.doc_embeddings is not None:
            q_vec = np.asarray(self.st_model.encode([query], normalize_embeddings=True)[0], dtype=np.float32)
            sims = self.doc_embeddings[candidates] @ q_vec
            return [candidates[i] for i in np.argsort(-sims)]

        q_cnt = Counter(tokenize_zh(query))
        q_w = {t: (1.0 + math.log(c)) * self._idf.get(t, 1.0) for t, c in q_cnt.items()}
        q_norm = math.sqrt(sum(w * w for w in q_w.values())) or 1.0
        scored = []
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
        scored = []
        for idx in candidates:
            d_cnt = self._doc_counters[idx]
            score = sum(d_cnt[t] * self._idf.get(t, 1.0) for t in q_terms if t in d_cnt)
            if q_lower and q_lower in self.chunks[idx]["text"].lower():
                score += 5.0
            scored.append((score, idx))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [idx for _, idx in scored]

    def search(self, query: str, top_k: int = 8) -> list[dict]:
        candidates = list(range(len(self.chunks)))
        if not candidates:
            return []
        dense_rank = {idx: r for r, idx in enumerate(self._dense_or_tfidf_ranking(query, candidates), 1)}
        kw_rank = {idx: r for r, idx in enumerate(self._keyword_ranking(query, candidates), 1)}
        rrf = {idx: (1.0 / (self.rrf_k + dense_rank[idx])) + (1.0 / (self.rrf_k + kw_rank[idx])) for idx in candidates}
        fused = sorted(candidates, key=lambda i: rrf[i], reverse=True)[:top_k]
        return [
            {
                "chunk_id": self.chunks[i]["chunk_id"],
                "title": self.chunks[i]["title"],
                "section": self.chunks[i].get("section", ""),
                "rel_path": self.chunks[i].get("rel_path", ""),
                "rrf_score": round(rrf[i], 6),
                "text": self.chunks[i]["text"],
            }
            for i in fused
        ]
