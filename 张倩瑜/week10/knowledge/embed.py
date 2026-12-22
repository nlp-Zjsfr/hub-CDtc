"""本地句向量。查询加指令，文档不加。向量做 L2 归一化，内积等于余弦。"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR_NAME = "Qwen3-Embedding-0.6B"
HF_ID = "Qwen/Qwen3-Embedding-0.6B"
DIM = 1024
QUERY_INSTRUCTION = (
    "Given a question about credit risk or market risk regulation, "
    "retrieve the passage that answers it"
)

_EMBEDDER = None


def model_dir() -> Path:
    explicit = os.getenv("EMBED_MODEL_DIR", "").strip()
    if explicit:
        return Path(explicit)
    return ROOT / "models" / MODEL_DIR_NAME


def _has_weights(path: Path) -> bool:
    if not path.is_dir():
        return False
    return any(path.glob("*.safetensors")) or (path / "pytorch_model.bin").is_file()


def ensure_model() -> Path:
    path = model_dir()
    if _has_weights(path):
        return path
    path.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import snapshot_download
    snapshot_download(HF_ID, local_dir=str(path))
    if not _has_weights(path):
        raise FileNotFoundError(f"模型下载后仍没有权重：{path}")
    return path


class Embedder:
    def __init__(self) -> None:
        os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
        self.path = ensure_model()
        self.dim = DIM
        self._device = _device()
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            try:
                self._model = SentenceTransformer(str(self.path), device=self._device)
            except Exception:
                if self._device == "cpu":
                    raise
                self._device = "cpu"
                self._model = SentenceTransformer(str(self.path), device="cpu")
            self._model.max_seq_length = 512
        return self._model

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype="float32")
        return self._encode(texts)

    def embed_query(self, text: str) -> np.ndarray:
        prompts = getattr(self.model, "prompts", None) or {}
        if "query" in prompts:
            vecs = self._encode([text], prompt_name="query")
        else:
            instructed = f"Instruct: {QUERY_INSTRUCTION}\nQuery: {text}"
            vecs = self._encode([instructed])
        return vecs

    def _encode(self, texts: list[str], **kwargs) -> np.ndarray:
        vecs = self.model.encode(
            texts,
            batch_size=16,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=len(texts) > 32,
            **kwargs,
        )
        vecs = np.asarray(vecs, dtype="float32")
        if vecs.ndim == 1:
            vecs = vecs.reshape(1, -1)
        if vecs.shape[1] != self.dim:
            raise ValueError(f"向量维度是 {vecs.shape[1]}，期望 {self.dim}")
        return vecs

    def describe(self) -> str:
        return f"Qwen3-Embedding-0.6B dim={self.dim} device={self._device} metric=inner_product"


def get_embedder() -> Embedder:
    global _EMBEDDER
    if _EMBEDDER is None:
        _EMBEDDER = Embedder()
    return _EMBEDDER


def _device() -> str:
    forced = os.getenv("EMBED_DEVICE", "").strip()
    if forced:
        return forced
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"
