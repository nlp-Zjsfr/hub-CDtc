"""两路召回：FAISS 向量索引，和 BM25。融合用排名，不用原始分数。

向量是 Qwen3-Embedding-0.6B。文档向量已 L2 归一化，IndexFlatIP 的内积就是余弦。
查询侧加指令，文档侧不加。元数据过滤用 FAISS 的 IDSelector，在搜索时生效。
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

TOKEN = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?%?", re.I)

# 中文问句先补英文术语，再交给词法索引。这是查询改写，不是翻译模型。
EXPANSIONS: list[tuple[str, str]] = [
    ("违约概率", "probability of default PD"),
    ("违约损失率", "loss given default LGD"),
    ("违约损失", "loss given default LGD"),
    ("违约风险暴露", "exposure at default EAD"),
    ("有效期限", "effective maturity"),
    ("信用转换系数", "credit conversion factor CCF off-balance sheet"),
    ("表外", "off-balance sheet credit conversion factor"),
    ("信用风险标准法", "standardised approach standardized approach CRE20"),
    ("标准法", "standardised approach standardized approach"),
    ("内部评级法", "internal ratings-based IRB PD LGD EAD"),
    ("内部评级", "internal ratings-based IRB"),
    ("预期尾部损失", "expected shortfall"),
    ("预期短缺", "expected shortfall"),
    ("风险价值", "value-at-risk VaR"),
    ("敏感度", "sensitivities delta vega curvature"),
    ("曲率", "curvature"),
    ("剩余风险附加", "residual risk add-on RRAO"),
    ("剩余风险", "residual risk add-on"),
    ("违约风险资本", "default risk capital DRC"),
    ("交易对手信用风险", "counterparty credit risk"),
    ("交易对手", "counterparty credit risk"),
    ("外部评级", "external rating"),
    ("市场风险", "market risk"),
    ("内部模型法", "internal models approach IMA expected shortfall"),
]


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in TOKEN.findall(text or "")]


def rewrite_query(query: str, regulator: str = "", family: str = "") -> str:
    text = query or ""
    extra = []
    for zh, en in EXPANSIONS:
        if zh in text:
            extra.append(en)
    # 过滤条件已经限制了来源，就不要再让机构名占满查询。
    if regulator:
        text = re.sub(regulator, " ", text, flags=re.I)
    if family:
        text = re.sub(family.replace("_", " "), " ", text, flags=re.I)
    return (text + " " + " ".join(extra)).strip()


INDEX_DIR = Path(__file__).resolve().parents[1] / "data" / "reg"


def build_faiss(chunks: list[dict], out_dir: Path = INDEX_DIR) -> dict:
    import faiss
    from knowledge.embed import get_embedder

    embedder = get_embedder()
    vectors = embedder.embed_documents([c["text"] for c in chunks])
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(np.ascontiguousarray(vectors))
    out_dir.mkdir(parents=True, exist_ok=True)
    # faiss 的 C 接口在 Windows 上打不开含中文的路径，所以先序列化再由 Python 写盘。
    blob = np.asarray(faiss.serialize_index(index))
    (out_dir / "faiss.bin").write_bytes(blob.tobytes())
    meta = {
        "model": "Qwen3-Embedding-0.6B",
        "dim": int(vectors.shape[1]),
        "count": int(vectors.shape[0]),
        "normalized": True,
        "metric": "inner_product",
        "describe": embedder.describe(),
    }
    (out_dir / "embed_meta.json").write_text(
        __import__("json").dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return meta


class Retriever:
    def __init__(self, chunks: list[dict], index_dir: Path = INDEX_DIR):
        import faiss
        self.chunks = chunks
        faiss_path = Path(index_dir) / "faiss.bin"
        if not faiss_path.is_file():
            raise FileNotFoundError(f"没有向量索引 {faiss_path}。先运行 python knowledge/build.py")
        raw = np.frombuffer(faiss_path.read_bytes(), dtype="uint8")
        self.faiss_index = faiss.deserialize_index(raw)
        if self.faiss_index.ntotal != len(chunks):
            raise RuntimeError(
                f"向量条数 {self.faiss_index.ntotal} 和分块 {len(chunks)} 对不上，需要重新建索引。"
            )
        self._embedder = None
        docs = [tokenize(c["text"]) for c in chunks]
        self.docs = docs
        df: dict[str, int] = defaultdict(int)
        for toks in docs:
            for t in set(toks):
                df[t] += 1
        self.df = dict(df)
        self.n = len(docs)
        self.avgdl = (sum(len(t) for t in docs) / self.n) if docs else 1.0
        self.idf = {
            t: math.log(1 + (self.n - f + 0.5) / (f + 0.5))
            for t, f in self.df.items()
        }

    def _mask(self, regulator: str, family: str, include_scheduled: bool, as_of: str) -> list[int]:
        ids = []
        for i, c in enumerate(self.chunks):
            if regulator and c["regulator"].lower() != regulator.lower():
                continue
            if family and c["family"] != family:
                continue
            if not include_scheduled and c["inforce"] > as_of:
                continue
            ids.append(i)
        return ids

    def _bm25(self, q_tokens: list[str], ids: list[int], k1: float = 1.5, b: float = 0.75) -> list[tuple[int, float]]:
        q_counts = Counter(q_tokens)
        scored = []
        for i in ids:
            toks = self.docs[i]
            if not toks:
                continue
            tf = Counter(toks)
            dl = len(toks)
            score = 0.0
            for term, qf in q_counts.items():
                if term not in tf:
                    continue
                idf = self.idf.get(term, 0.0)
                freq = tf[term]
                denom = freq + k1 * (1 - b + b * dl / self.avgdl)
                score += idf * (freq * (k1 + 1) / denom) * qf
            if score > 0:
                scored.append((i, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    def _embedder_or_load(self):
        if self._embedder is None:
            from knowledge.embed import get_embedder
            self._embedder = get_embedder()
        return self._embedder

    def _vector(self, query: str, ids: list[int], top_k: int) -> list[tuple[int, float]]:
        import faiss
        if not ids or not query.strip():
            return []
        query_vec = np.ascontiguousarray(self._embedder_or_load().embed_query(query))
        selector = faiss.IDSelectorBatch(np.asarray(ids, dtype="int64"))
        params = faiss.SearchParameters()
        params.sel = selector
        scores, idxs = self.faiss_index.search(query_vec, min(top_k, len(ids)), params=params)
        ranked = []
        for idx, score in zip(idxs[0], scores[0]):
            if int(idx) < 0 or float(score) <= 0:
                continue
            ranked.append((int(idx), float(score)))
        return ranked

    @staticmethod
    def _rrf(rankings: list[list[int]], k: int = 60, depth: int = 20) -> list[int]:
        scores: dict[int, float] = defaultdict(float)
        for ranking in rankings:
            for rank, idx in enumerate(ranking[:depth], start=1):
                scores[idx] += 1.0 / (k + rank)
        return sorted(scores, key=lambda i: scores[i], reverse=True)

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        mode: str = "hybrid",
        regulator: str = "",
        family: str = "",
        include_scheduled: bool = False,
        as_of: str = "2026-12-18",
    ) -> list[dict]:
        rewritten = rewrite_query(query, regulator, family)
        ids = self._mask(regulator, family, include_scheduled, as_of)
        if not ids or not rewritten.strip():
            return []
        mode = mode if mode in {"vector", "bm25", "hybrid"} else "hybrid"
        vec_rank = [i for i, _ in self._vector(rewritten, ids, 20)] if mode in {"vector", "hybrid"} else []
        bm_rank = [i for i, _ in self._bm25(tokenize(rewritten), ids)] if mode in {"bm25", "hybrid"} else []
        if mode == "vector":
            order = vec_rank
        elif mode == "bm25":
            order = bm_rank
        else:
            order = self._rrf([vec_rank, bm_rank])
        hits = []
        for idx in order[:top_k]:
            c = self.chunks[idx]
            hits.append({
                "chunk_id": c["chunk_id"],
                "source_id": c["source_id"],
                "regulator": c["regulator"],
                "family": c["family"],
                "inforce": c["inforce"],
                "title": c["title"],
                "url": c["url"],
                "para_id": c["para_id"],
                "heading": c["heading"],
                "text": c["text"],
                "rewritten_query": rewritten,
            })
        return hits
