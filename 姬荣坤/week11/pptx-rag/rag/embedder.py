"""本地 Qwen3-Embedding-0.6B 向量编码器（Bi-Encoder）。

模型目录由用户指定：
    D:\\deeplearning\\week10\\homework\\qianwen

不依赖 sentence-transformers：直接使用 transformers + PyTorch，按官方
Qwen3-Embedding 的方式做 last-token pooling，并 L2 归一化。查询侧使用官方
检索任务 instruction，文档侧不加 instruction。

索引构建时编码全部 chunk，保存为 embeddings.npy；每次提问时用同一模型
编码问题，和文档向量做余弦相似度（归一化后的点积）。
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from rag.config import (
    DEFAULT_EMBEDDING_MODEL_PATH,
    DEFAULT_EMBEDDING_META_PATH,
    DEFAULT_EMBEDDINGS_PATH,
    env_or_registry,
)

MODEL_NAME = "Qwen3-Embedding-0.6B"
EMBEDDINGS_FILENAME = "embeddings.npy"
EMBEDDING_META_FILENAME = "embedding_meta.json"
QUERY_INSTRUCTION = (
    "Given a web search query, retrieve relevant passages that answer the query"
)
QUERY_PREFIX = f"Instruct: {QUERY_INSTRUCTION}\nQuery:"
QUERY_SUFFIX_SEP = ""  # 官方 Transformers 示例是 "Query:" + 问题，没有额外空格


class EmbeddingError(RuntimeError):
    """向量模型加载/编码失败。"""


def corpus_sha256(chunks: Sequence[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(str(chunk.get("slide", "")).encode("utf-8"))
        digest.update(b"\x1f")
        digest.update(str(chunk.get("content", "")).encode("utf-8"))
        digest.update(b"\x1e")
    return digest.hexdigest()


def format_query(query: str) -> str:
    return f"{QUERY_PREFIX}{query}{QUERY_SUFFIX_SEP}"


class QwenEmbedder:
    """本地 Bi-Encoder，负责文档/问题编码。"""

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        device: str | None = None,
        max_length: int = 2048,
        batch_size: int = 4,
        query_cache_size: int = 128,
    ):
        self.model_path = Path(model_path or default_model_path()).expanduser().resolve()
        if not self.model_path.exists():
            raise EmbeddingError(
                f"找不到 embedding 模型目录：{self.model_path}。"
                "请确认模型路径，或用环境变量 EMBEDDING_MODEL_PATH 指定。"
            )
        self.max_length = max(128, int(max_length))
        self.batch_size = max(1, int(batch_size))
        self._query_cache_size = max(1, int(query_cache_size))
        self._query_cache: dict[str, np.ndarray] = {}
        self._query_cache_order: list[str] = []
        self.lock = threading.RLock()

        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ImportError as exc:
            raise EmbeddingError(
                "缺少 transformers / torch，请先执行 pip install -r requirements.txt"
            ) from exc

        self.torch = torch
        if device:
            target = device
        elif torch.cuda.is_available():
            target = "cuda"
        else:
            target = "cpu"
        self.device = torch.device(target)
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                str(self.model_path),
                padding_side="left",
                local_files_only=True,
            )
            self.model = AutoModel.from_pretrained(
                str(self.model_path),
                torch_dtype=self.dtype,
                local_files_only=True,
            )
            self.model.to(self.device)
            self.model.eval()
        except Exception as exc:
            raise EmbeddingError(
                f"加载 embedding 模型失败（{self.model_path}）：{type(exc).__name__}: {exc}"
            ) from exc

    # ── 编码原语 ────────────────────────────────────────────────────────────
    def _last_token_pool(self, hidden, attention_mask):
        torch = self.torch
        left_padding = bool(attention_mask[:, -1].sum() == attention_mask.shape[0])
        if left_padding:
            return hidden[:, -1]
        lengths = attention_mask.sum(dim=1) - 1
        batch = hidden.shape[0]
        return hidden[
            torch.arange(batch, device=hidden.device),
            lengths,
        ]

    def encode_texts(self, texts: Sequence[str], *, as_query: bool = False) -> np.ndarray:
        """返回 float32、L2 归一化的 (N, 1024) 向量。"""
        texts = [str(text or "") for text in texts]
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        if as_query:
            texts = [format_query(text) for text in texts]

        torch = self.torch
        rows: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(texts), self.batch_size):
                batch = texts[start:start + self.batch_size]
                encoded = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                encoded = encoded.to(self.device)
                outputs = self.model(**encoded)
                pooled = self._last_token_pool(
                    outputs.last_hidden_state,
                    encoded["attention_mask"],
                )
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
                rows.append(pooled.detach().float().cpu().numpy())
        return np.vstack(rows).astype(np.float32, copy=False)

    def encode_query(self, query: str) -> np.ndarray:
        """编码单个问题，带一个小型查询缓存。"""
        text = str(query or "").strip()
        with self.lock:
            cached = self._query_cache.get(text)
            if cached is not None:
                return cached
            vector = self.encode_texts([text], as_query=True)[0]
            self._query_cache[text] = vector
            self._query_cache_order.append(text)
            while len(self._query_cache_order) > self._query_cache_size:
                old = self._query_cache_order.pop(0)
                self._query_cache.pop(old, None)
            return vector

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        return self.encode_texts(texts, as_query=False)

    @property
    def dimension(self) -> int:
        # 从模型配置读取，避免把 1024 写死。
        config = getattr(getattr(self.model, "config", None), "hidden_size", None)
        return int(config or 1024)


# 全局模型缓存：网页多次请求复用同一份 GPU 模型。
_MODEL_LOCK = threading.RLock()
_MODEL_CACHE: dict[tuple[str, str, int], QwenEmbedder] = {}


def default_model_path() -> Path:
    override = env_or_registry("EMBEDDING_MODEL_PATH")
    return Path(override) if override else DEFAULT_EMBEDDING_MODEL_PATH


def get_embedder(
    model_path: str | Path | None = None,
    *,
    device: str | None = None,
    max_length: int = 2048,
    batch_size: int = 4,
) -> QwenEmbedder:
    path = Path(model_path or default_model_path()).expanduser().resolve()
    key = (str(path), str(device or ("cuda" if _cuda_available() else "cpu")), int(max_length))
    with _MODEL_LOCK:
        cached = _MODEL_CACHE.get(key)
        if cached is not None:
            return cached
        embedder = QwenEmbedder(
            path,
            device=device,
            max_length=max_length,
            batch_size=batch_size,
        )
        _MODEL_CACHE[key] = embedder
        return embedder


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def clear_embedder_cache() -> None:
    with _MODEL_LOCK:
        _MODEL_CACHE.clear()


# ── 索引构建辅助 ───────────────────────────────────────────────────────────
def build_corpus_embeddings(
    chunks: Sequence[dict[str, Any]],
    *,
    model_path: str | Path | None = None,
    device: str | None = None,
    max_length: int = 2048,
    batch_size: int = 4,
) -> tuple[np.ndarray, dict[str, Any]]:
    embedder = get_embedder(
        model_path,
        device=device,
        max_length=max_length,
        batch_size=batch_size,
    )
    started = time.time()
    texts = [str(chunk.get("content", "")) for chunk in chunks]
    vectors = embedder.encode_documents(texts)
    meta = {
        "model_name": MODEL_NAME,
        "model_path": str(embedder.model_path),
        "dimension": int(vectors.shape[1]) if vectors.ndim == 2 else 0,
        "doc_count": len(chunks),
        "corpus_sha256": corpus_sha256(chunks),
        "normalized": True,
        "device": str(embedder.device),
        "dtype": str(embedder.dtype),
        "max_length": embedder.max_length,
        "query_instruction": QUERY_INSTRUCTION,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "elapsed_s": round(time.time() - started, 2),
    }
    return vectors, meta


def save_corpus_embeddings(
    vectors: np.ndarray,
    meta: dict[str, Any],
    *,
    embeddings_path: str | Path = DEFAULT_EMBEDDINGS_PATH,
    meta_path: str | Path = DEFAULT_EMBEDDING_META_PATH,
) -> None:
    embeddings_path = Path(embeddings_path)
    meta_path = Path(meta_path)
    embeddings_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_npy = embeddings_path.with_suffix(embeddings_path.suffix + ".tmp")
    # np.save 对不含 .npy 后缀的路径会自动补后缀；用文件对象写入临时文件，
    # 再把临时文件原子替换成 embeddings.npy。
    with open(tmp_npy, "wb") as handle:
        np.save(handle, np.asarray(vectors, dtype=np.float32))
    os.replace(tmp_npy, embeddings_path)
    tmp_meta = meta_path.with_suffix(meta_path.suffix + ".tmp")
    tmp_meta.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(tmp_meta, meta_path)


def load_corpus_embeddings(
    *,
    embeddings_path: str | Path = DEFAULT_EMBEDDINGS_PATH,
    meta_path: str | Path = DEFAULT_EMBEDDING_META_PATH,
) -> tuple[np.ndarray, dict[str, Any]]:
    embeddings_path = Path(embeddings_path)
    meta_path = Path(meta_path)
    if not embeddings_path.exists() or not meta_path.exists():
        raise EmbeddingError(
            f"找不到向量索引：{embeddings_path} / {meta_path}。"
            "请运行 python rag/ingest.py 生成文档向量。"
        )
    vectors = np.load(embeddings_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if vectors.ndim != 2:
        raise EmbeddingError("embeddings.npy 维度异常，应为 (N, D)。")
    return vectors.astype(np.float32, copy=False), meta
