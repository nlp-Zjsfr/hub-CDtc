"""阶段 3：Cross-Encoder 精排（未安装本地模型时自动降级为 DeepSeek API 相关性打分）。"""

import json
from pathlib import Path

from openai import OpenAI

from config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_CHAT_MODEL, LOCAL_RERANKER_MODEL

try:
    from sentence_transformers import CrossEncoder

    _HAS_CE = True
except ImportError:
    _HAS_CE = False

try:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    _HAS_HF = True
except ImportError:
    _HAS_HF = False


class _HFCrossEncoder:
    """不依赖 sentence-transformers，直接用 torch + transformers 加载本地 BGE Cross-Encoder 精排模型。"""

    def __init__(self, model_path: str):
        self.device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path).to(self.device)
        self.model.eval()

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        with torch.no_grad():
            enc = self.tokenizer(
                pairs, padding=True, truncation=True, max_length=512, return_tensors="pt"
            ).to(self.device)
            logits = self.model(**enc).logits.view(-1)
            return logits.cpu().tolist()


class PolicyReranker:
    """对 RRF 召回候选片段进行相关性精排。"""

    def __init__(self, ce_model_name: str = LOCAL_RERANKER_MODEL):
        self.ce_model = None
        if _HAS_CE:
            try:
                self.ce_model = CrossEncoder(ce_model_name)
            except Exception:
                self.ce_model = None
        elif _HAS_HF and Path(ce_model_name).is_dir():
            try:
                self.ce_model = _HFCrossEncoder(ce_model_name)
            except Exception:
                self.ce_model = None
        self.llm = (
            OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
            if DEEPSEEK_API_KEY
            else None
        )

    def rerank(self, query: str, candidates: list[dict], top_n: int = 4) -> list[dict]:
        if len(candidates) <= top_n:
            return candidates

        if self.ce_model is not None:
            scores = self.ce_model.predict([(query, c["text"]) for c in candidates])
            ranked = sorted(zip(scores, candidates), key=lambda x: float(x[0]), reverse=True)
            return [{**c, "rerank_score": round(float(s), 4), "rerank_mode": "cross_encoder"} for s, c in ranked[:top_n]]

        if self.llm is not None:
            compact = [
                {"idx": i, "title": c["title"], "snippet": c["text"][:300]}
                for i, c in enumerate(candidates)
            ]
            prompt = (
                f"问题：{query}\n"
                '请给以下候选片段打分(0-10整数)，仅返回 JSON 数组 [{"idx":0,"score":8}]：\n'
                f"{json.dumps(compact, ensure_ascii=False)}"
            )
            try:
                resp = self.llm.chat.completions.create(
                    model=DEEPSEEK_CHAT_MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                )
                txt = resp.choices[0].message.content or "[]"
                s, e = txt.find("["), txt.rfind("]")
                if s != -1 and e != -1:
                    smap = {
                        int(x["idx"]): float(x.get("score", 0))
                        for x in json.loads(txt[s : e + 1])
                        if "idx" in x
                    }
                    ranked = sorted(
                        enumerate(candidates),
                        key=lambda p: smap.get(p[0], 0.0),
                        reverse=True,
                    )
                    return [
                        {**c, "rerank_score": round(smap.get(idx, 0.0), 2), "rerank_mode": "deepseek_llm"}
                        for idx, c in ranked[:top_n]
                    ]
            except Exception:
                pass

        return [{**c, "rerank_score": None, "rerank_mode": "rrf_only"} for c in candidates[:top_n]]
