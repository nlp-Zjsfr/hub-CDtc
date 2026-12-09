#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
text_similarity_cli.py —— 工具 1：命令行（CLI）模式的文本去重 / 相似度判断
==========================================================================

用途
----
给两句话，判断它们是不是在说同一件事（是否相似 / 重复），并输出结构化
JSON。agent 会以「子进程 + CLI」的方式调用它，解析 stdout 里的 JSON 作为
Observation。

支持的方法（全部来自 week8 文本匹配作业，模型均已训练好）
----------------------------------------------------------
  edit               编辑距离（归一化 Levenshtein），纯字面，无需模型
  tfidf              字符 1~3 gram TF-IDF 余弦相似度
  bm25               Okapi BM25（单字 + 双字 token），对称归一化
  biencoder          BiEncoder(cosine) checkpoint
  biencoder_triplet  BiEncoder(triplet + hard negative) checkpoint
  crossencoder       CrossEncoder checkpoint（测试集 F1 最高，推荐）
  llm                DeepSeek zero-shot 判定（需要 DEEPSEEK_API_KEY）
  auto               默认：crossencoder 可用就用它，否则退回 bm25
  all                依次运行 edit/tfidf/bm25/biencoder/crossencoder，
                     再按多数投票给出 consensus（--include-llm 可加 LLM）

阈值
----
  * 神经模型：默认读取 checkpoint 里保存的验证集阈值（result.md 同款）。
  * 词面方法：result.md 里的阈值是「正例 F1 最优」选出来的，数值很低
    （例如编辑距离 0.0698），用于 F1 评测没问题，但直接做去重会把大量
    不相关句子判成重复。因此本工具提供两种 profile：
      --profile dedup  （默认）按 precision≈0.8 重新标定的去重阈值
      --profile report           result.md 里的原始阈值
  * 也可以用 --threshold 手动覆盖（只允许配合单一方法使用）。

用法
----
  python text_similarity_cli.py --s1 "我要还款" --s2 "怎么还款" --method crossencoder
  python text_similarity_cli.py --s1 "我要还款" --s2 "今天天气不错" --method bm25 --json
  python text_similarity_cli.py --s1 "A" --s2 "B" --method all --json
  python text_similarity_cli.py --list-methods
  python text_similarity_cli.py --self-test

JSON 输出示例
-------------
  {
    "ok": true, "tool": "text_similarity", "method": "crossencoder",
    "method_label": "CrossEncoder",
    "sentence1": "我要还款", "sentence2": "怎么还款",
    "score": 0.9812, "threshold": 0.5, "similar": true, "label": 1,
    "verdict": "相似（重复）", "score_kind": "similarity",
    "elapsed_ms": 5230.1,
    "extra": {"checkpoint": "...", "device": "cuda", "max_length": 128}
  }

依赖：numpy / scikit-learn / torch / transformers / openai（按方法懒加载）。
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
import unicodedata
import warnings
from collections import Counter
from pathlib import Path

# ============================================================================
# 0. 路径与默认配置
# ============================================================================

TOOL_DIR = Path(__file__).resolve().parent

# week8 文本匹配作业目录；可用环境变量 TEXT_MATCH_HOME 覆盖
WEEK8_HOME = Path(os.environ.get(
    "TEXT_MATCH_HOME",
    r"D:\deeplearning\week8\week8-文本匹配\week8-文本匹配\homework",
))
DEFAULT_DATA_DIR = WEEK8_HOME / "data"
DEFAULT_CKPT_DIR = WEEK8_HOME / "outputs"

METHOD_ORDER = ["edit", "tfidf", "bm25", "biencoder", "biencoder_triplet",
                "crossencoder", "llm"]
ALL_METHODS = ["edit", "tfidf", "bm25", "biencoder", "crossencoder"]

METHOD_SPECS = {
    "edit": {
        "label": "编辑距离",
        "family": "词面基线",
        "dedup": 0.35,       # validation 上 precision≈0.80
        "report": 0.0698,    # result.md：正例 F1 最优
        "desc": "归一化 Levenshtein 相似度 1 - dist/max(len)，纯字面",
    },
    "tfidf": {
        "label": "TF-IDF(char 1-3)",
        "family": "词面基线",
        "dedup": 0.25,       # validation 上 precision≈0.80
        "report": 0.0280,
        "desc": "字符 1~3 gram TF-IDF 余弦相似度，需用训练语料拟合 idf",
    },
    "bm25": {
        "label": "BM25(k1=1.5, b=0.75)",
        "family": "词面基线",
        "dedup": 0.40,       # validation 上 precision≈0.80
        "report": 0.1054,
        "desc": "单字+双字 token 的 Okapi BM25，对称自归一化",
    },
    "biencoder": {
        "label": "BiEncoder(cosine)",
        "family": "表示型双塔",
        "ckpt": DEFAULT_CKPT_DIR / "biencoder" / "biencoder_best.pt",
        "desc": "BERT mean pooling 句向量余弦，checkpoint 阈值",
    },
    "biencoder_triplet": {
        "label": "BiEncoder(triplet)",
        "family": "表示型双塔",
        "ckpt": DEFAULT_CKPT_DIR / "biencoder" / "biencoder_triplet_best.pt",
        "desc": "cosine checkpoint 继续用 triplet + 难负例训练",
    },
    "crossencoder": {
        "label": "CrossEncoder",
        "family": "交互型",
        "ckpt": DEFAULT_CKPT_DIR / "crossencoder" / "crossencoder_best.pt",
        "desc": "把两句话拼接过 BERT 做二分类，精度最高",
    },
    "llm": {
        "label": "DeepSeek zero-shot",
        "family": "大模型",
        "desc": "调用 DeepSeek 直接判断，需要 DEEPSEEK_API_KEY",
    },
}

# all 模式下多数投票平票时的优先级
CONSENSUS_PRIORITY = ["crossencoder", "biencoder", "biencoder_triplet",
                      "bm25", "tfidf", "edit", "llm"]

LLM_SYSTEM_PROMPT = (
    "你是一名中文语义匹配标注员。请判断两句话是否在表达同一类诉求/同一个问题"
    "（语义相关），不要只看字面是否相似。\n"
    "- 忽略措辞、语序、口语化、错别字、缩写、句子长短和省略；\n"
    "- 只要核心意图相同（例如都在问还款时间、都在问怎么关闭），就判相关；\n"
    "- 如果问的是不同的事情（即使有相同关键词），判不相关。\n"
    '只输出一个 JSON 对象：{"label": 1} 表示相关，{"label": 0} 表示不相关。'
    "不要解释。"
)
LLM_USER_TEMPLATE = "句子1：{sentence1}\n句子2：{sentence2}\n\n这两句话是否相关？只输出 JSON。"


class ToolError(RuntimeError):
    """工具内部可预期的错误（缺文件、缺 key、参数不合法等）。"""


# ============================================================================
# 1. 文本工具函数
# ============================================================================

def normalize_text(text: str) -> str:
    """NFKC 规范化（全角转半角）+ 小写 + 合并空白。"""
    text = unicodedata.normalize("NFKC", str(text)).lower()
    return " ".join(text.split())


def compact_text(text: str) -> str:
    """去掉空白，用于字符级比较。"""
    return normalize_text(text).replace(" ", "")


def char_ngram_tokens(text: str) -> list[str]:
    """中文 token：单字 + 相邻双字（不依赖分词）。"""
    compact = compact_text(text)
    tokens = list(compact)
    tokens.extend(compact[i:i + 2] for i in range(len(compact) - 1))
    return tokens


def levenshtein_distance(a: str, b: str) -> int:
    """经典编辑距离，滚动数组。"""
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    previous = list(range(len(b) + 1))
    for i, ch_a in enumerate(a, 1):
        current = [i]
        for j, ch_b in enumerate(b, 1):
            current.append(min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (ch_a != ch_b),
            ))
        previous = current
    return previous[-1]


def edit_similarity(sentence1: str, sentence2: str) -> float:
    """归一化编辑距离相似度，取值 [0, 1]。"""
    a, b = compact_text(sentence1), compact_text(sentence2)
    longest = max(len(a), len(b))
    if longest == 0:
        return 1.0
    return 1.0 - levenshtein_distance(a, b) / longest


# ============================================================================
# 2. 词面方法：TF-IDF / BM25
# ============================================================================

class TfidfMatcher:
    """字符 1~3 gram TF-IDF 余弦相似度。"""

    name = "TF-IDF(char 1-3)"

    def __init__(self, ngram_range: tuple[int, int] = (1, 3)):
        import numpy as np
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.vectorizer = TfidfVectorizer(
            analyzer="char",
            ngram_range=ngram_range,
            min_df=1,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )

    def fit(self, corpus: list[str]) -> "TfidfMatcher":
        self.vectorizer.fit([normalize_text(s) for s in corpus])
        return self

    def similarity(self, sentence1: str, sentence2: str) -> float:
        left = self.vectorizer.transform([normalize_text(sentence1)])
        right = self.vectorizer.transform([normalize_text(sentence2)])
        return float(left.multiply(right).sum())

    def extra(self) -> dict:
        return {"features": len(self.vectorizer.vocabulary_)}


class BM25Matcher:
    """Okapi BM25 + 对称自归一化（与 week8 base.py 一致）。"""

    name = "BM25(k1=1.5, b=0.75)"

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.avgdl = 0.0
        self.idf: dict[str, float] = {}
        self.unseen_idf = 0.0
        self.n_docs = 0

    def fit(self, corpus: list[str]) -> "BM25Matcher":
        df: Counter[str] = Counter()
        total_len = 0
        for sentence in corpus:
            tokens = char_ngram_tokens(sentence)
            total_len += len(tokens)
            df.update(set(tokens))
        self.n_docs = len(corpus)
        self.avgdl = total_len / self.n_docs if self.n_docs else 0.0
        self.idf = {term: math.log(1 + (self.n_docs - freq + 0.5) / (freq + 0.5))
                    for term, freq in df.items()}
        self.unseen_idf = math.log(1 + (self.n_docs + 0.5) / 0.5)
        return self

    def _score(self, query_tokens: list[str], doc_tokens: list[str]) -> float:
        if not query_tokens or not doc_tokens:
            return 0.0
        tf = Counter(doc_tokens)
        dl = len(doc_tokens)
        norm = self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1.0))
        total = 0.0
        for term in set(query_tokens):
            freq = tf.get(term)
            if freq:
                total += (self.idf.get(term, self.unseen_idf) * freq
                          * (self.k1 + 1) / (freq + norm))
        return total

    def similarity(self, sentence1: str, sentence2: str) -> float:
        tokens1 = char_ngram_tokens(sentence1)
        tokens2 = char_ngram_tokens(sentence2)
        self1 = self._score(tokens1, tokens1)
        self2 = self._score(tokens2, tokens2)
        if self1 <= 0.0 or self2 <= 0.0:
            return 0.0
        return 0.5 * (self._score(tokens2, tokens1) / self1
                      + self._score(tokens1, tokens2) / self2)

    def extra(self) -> dict:
        return {"corpus_size": self.n_docs, "avg_tokens": round(self.avgdl, 2)}


# ============================================================================
# 3. 神经方法：BiEncoder / CrossEncoder
# ============================================================================

def _resolve_device(torch, requested: str):
    if requested == "auto":
        # 这是「一次进程只判一对句子」的 CLI：每次都要重新加载 400MB
        # checkpoint，单对推理用 CPU 反而更快（省掉 CUDA 初始化和 H2D 拷贝）。
        # 需要 GPU 时请显式传 --device cuda。
        return torch.device("cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return device


def _resolve_bert_path(ckpt: dict, override: str | None) -> Path:
    candidates = []
    if override:
        candidates.append(Path(override))
    if ckpt.get("bert_path"):
        candidates.append(Path(ckpt["bert_path"]))
    candidates.append(WEEK8_HOME / "bert-base-chinese")
    for candidate in candidates:
        if candidate.exists() and (candidate / "config.json").exists():
            return candidate
    raise ToolError(
        "找不到 BERT 目录。已尝试："
        + "；".join(str(c) for c in candidates)
        + "。可用 --bert-path 指定 bert-base-chinese 的路径。"
    )


class NeuralMatcher:
    """加载一个 BERT checkpoint，封装单对句子的打分。"""

    def __init__(self, kind: str, ckpt_path: Path, device: str = "auto",
                 bert_override: str | None = None):
        if not ckpt_path.exists():
            raise ToolError(f"找不到 checkpoint：{ckpt_path}")
        try:
            import torch
            from torch import nn
            from transformers import BertConfig, BertModel, BertTokenizer
        except ImportError as exc:  # pragma: no cover
            raise ToolError(f"缺少依赖：{exc}。请安装 torch / transformers。") from exc

        warnings.filterwarnings("ignore")
        try:
            import transformers
            transformers.logging.set_verbosity_error()
        except Exception:
            pass

        self.torch = torch
        self.kind = kind
        self.ckpt_path = ckpt_path
        self.device = _resolve_device(torch, device)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        bert_path = _resolve_bert_path(ckpt, bert_override)
        config = BertConfig.from_pretrained(str(bert_path))
        num_layers = int(ckpt.get("num_hidden_layers") or 0)
        if num_layers > 0:
            config.num_hidden_layers = num_layers

        if kind == "biencoder":
            pool = ckpt.get("pool", "mean")

            class _BiEncoder(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.bert = BertModel(config)
                    self.pool = pool

                def encode(self, input_ids, attention_mask):
                    out = self.bert(input_ids=input_ids,
                                    attention_mask=attention_mask,
                                    return_dict=True)
                    hidden = out.last_hidden_state
                    if self.pool == "cls":
                        vec = hidden[:, 0, :]
                    else:
                        mask = attention_mask.unsqueeze(-1).float()
                        vec = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
                    return torch.nn.functional.normalize(vec, p=2, dim=-1)

            model = _BiEncoder()
        elif kind == "crossencoder":
            class _CrossEncoder(nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.bert = BertModel(config)
                    self.classifier = nn.Linear(config.hidden_size, 2)

                def forward(self, input_ids, attention_mask, token_type_ids):
                    out = self.bert(input_ids=input_ids,
                                    attention_mask=attention_mask,
                                    token_type_ids=token_type_ids,
                                    return_dict=True)
                    return self.classifier(out.last_hidden_state[:, 0, :])

            model = _CrossEncoder()
        else:  # pragma: no cover
            raise ToolError(f"未知神经方法：{kind}")

        missing, unexpected = model.load_state_dict(
            ckpt["model_state_dict"], strict=False)
        if missing:
            raise ToolError(
                f"checkpoint 与模型结构不匹配，缺少参数：{missing[:5]}"
            )
        model.to(self.device).eval()
        self.model = model
        self.tokenizer = BertTokenizer.from_pretrained(str(bert_path))
        self.max_length = int(ckpt.get("max_length", 128 if kind == "crossencoder" else 64))
        self.threshold = float(ckpt.get("threshold", 0.5))
        self.extra_info = {
            "checkpoint": str(ckpt_path),
            "bert_path": str(bert_path),
            "device": str(self.device),
            "max_length": self.max_length,
            "num_hidden_layers": config.num_hidden_layers,
            "unexpected_keys": len(unexpected),
        }

    def similarity(self, sentence1: str, sentence2: str) -> float:
        torch = self.torch
        if self.kind == "biencoder":
            enc = self.tokenizer(
                [sentence1, sentence2], padding=True, truncation=True,
                max_length=self.max_length, return_tensors="pt",
            )
            ids = enc["input_ids"].to(self.device)
            mask = enc["attention_mask"].to(self.device)
            with torch.inference_mode():
                emb = self.model.encode(ids, mask)
                return float((emb[0] * emb[1]).sum())
        else:
            enc = self.tokenizer(
                sentence1, sentence2, padding=True, truncation=True,
                max_length=self.max_length, return_tensors="pt",
            )
            inputs = {
                key: enc[key].to(self.device)
                for key in ("input_ids", "attention_mask", "token_type_ids")
                if key in enc
            }
            with torch.inference_mode():
                logits = self.model(**inputs)
                return float(torch.softmax(logits, dim=-1)[0, 1])

    def extra(self) -> dict:
        return dict(self.extra_info)


# ============================================================================
# 4. LLM 方法
# ============================================================================

def _env_or_registry(name: str) -> str:
    """先读环境变量；Windows 下回退到用户级环境变量（新开的终端通常已继承）。"""
    value = os.environ.get(name, "").strip()
    if value or os.name != "nt":
        return value
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
            return str(winreg.QueryValueEx(key, name)[0]).strip()
    except (OSError, ImportError):
        return ""


def _extract_json_object(text: str) -> dict | None:
    """从模型输出中截取第一个合法 JSON 对象。"""
    start = text.find("{")
    while start >= 0:
        depth, in_string, escaped = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
            else:
                if ch == '"':
                    in_string = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        try:
                            return json.loads(text[start:i + 1])
                        except json.JSONDecodeError:
                            break
        start = text.find("{", start + 1)
    return None


def _normalize_label(value) -> int | None:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return 1 if value >= 0.5 else 0
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "y", "相关", "同义", "相同", "是"):
        return 1
    if text in ("0", "false", "no", "n", "不相关", "不同义", "不同", "否"):
        return 0
    return None


def _parse_llm_label(raw: str) -> int | None:
    if not raw:
        return None
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text).strip()
    obj = _extract_json_object(text)
    if isinstance(obj, dict):
        for key in ("label", "related", "prediction", "is_related", "result"):
            if key in obj:
                label = _normalize_label(obj[key])
                if label is not None:
                    return label
    match = re.search(r'"(?:label|related)"\s*:\s*"?([01])"?', text,
                      flags=re.IGNORECASE)
    if match:
        return int(match.group(1))
    if re.search(r"不相关|不同义|不同", text):
        return 0
    if re.search(r"相关|同义|相同", text):
        return 1
    match = re.fullmatch(r"\s*([01])\s*", text)
    return int(match.group(1)) if match else None


def llm_judge(sentence1: str, sentence2: str, model: str | None = None,
              api_key: str | None = None, base_url: str | None = None) -> dict:
    """调用 DeepSeek 做零样本判断，返回 {label, raw, model}。"""
    key = api_key or _env_or_registry("DEEPSEEK_API_KEY")
    if not key:
        raise ToolError("没有 DEEPSEEK_API_KEY，无法使用 --method llm")
    base = base_url or _env_or_registry("DEEPSEEK_BASE_URL") or "https://api.deepseek.com"
    model = model or _env_or_registry("DEEPSEEK_MODEL_FLASH") or "deepseek-chat"
    try:
        from openai import OpenAI
    except ImportError as exc:  # pragma: no cover
        raise ToolError("缺少 openai 包，请先安装：pip install openai") from exc

    client = OpenAI(api_key=key, base_url=base)
    messages = [
        {"role": "system", "content": LLM_SYSTEM_PROMPT},
        {"role": "user", "content": LLM_USER_TEMPLATE.format(
            sentence1=sentence1, sentence2=sentence2)},
    ]
    kwargs = dict(model=model, messages=messages, temperature=0, max_tokens=64)
    try:
        response = client.chat.completions.create(
            **kwargs, extra_body={"thinking": {"type": "disabled"}})
    except Exception as exc:
        # 有些兼容端点不接受 thinking 参数，去掉后重试一次
        if "thinking" in str(exc).lower():
            response = client.chat.completions.create(**kwargs)
        else:
            raise ToolError(f"DeepSeek 调用失败：{type(exc).__name__}: {exc}") from exc

    raw = (response.choices[0].message.content or "").strip()
    label = _parse_llm_label(raw)
    if label is None:
        raise ToolError(f"无法解析 DeepSeek 返回：{raw[:200]!r}")
    return {"label": label, "raw": raw, "model": model}


# ============================================================================
# 5. 语料与执行引擎
# ============================================================================

_CORPUS_CACHE: dict[str, list[str]] = {}


def load_corpus(data_dir: Path) -> list[str]:
    """读取 train + validation 的句子，规范化后去重。"""
    key = str(data_dir.resolve())
    if key in _CORPUS_CACHE:
        return _CORPUS_CACHE[key]

    files = [data_dir / "train_sample_10k.jsonl", data_dir / "validation.jsonl"]
    existing = [path for path in files if path.exists()]
    if not existing:
        raise ToolError(
            f"找不到训练语料（{files[0]} / {files[1]}）。"
            "词面方法需要语料拟合 idf；可用 --data-dir 指定 week8 的 data 目录，"
            "或改用 --method edit / 神经方法。"
        )

    seen: set[str] = set()
    corpus: list[str] = []
    for path in existing:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                for field in ("sentence1", "sentence2"):
                    sentence = normalize_text(row[field])
                    if sentence and sentence not in seen:
                        seen.add(sentence)
                        corpus.append(sentence)
    if not corpus:
        raise ToolError(f"语料文件为空：{[str(p) for p in existing]}")
    _CORPUS_CACHE[key] = corpus
    return corpus


class SimilarityEngine:
    """按需加载语料 / 模型，避免 --method all 时重复加载。"""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.data_dir = Path(args.data_dir).resolve()
        self.ckpt_dir = Path(args.ckpt_dir).resolve()
        self._corpus: list[str] | None = None
        self._tfidf: TfidfMatcher | None = None
        self._bm25: BM25Matcher | None = None
        self._neural: dict[str, NeuralMatcher] = {}

    def _get_corpus(self) -> list[str]:
        if self._corpus is None:
            self._corpus = load_corpus(self.data_dir)
        return self._corpus

    def _get_tfidf(self) -> TfidfMatcher:
        if self._tfidf is None:
            self._tfidf = TfidfMatcher().fit(self._get_corpus())
        return self._tfidf

    def _get_bm25(self) -> BM25Matcher:
        if self._bm25 is None:
            self._bm25 = BM25Matcher().fit(self._get_corpus())
        return self._bm25

    def _get_neural(self, method: str) -> NeuralMatcher:
        if method not in self._neural:
            spec = METHOD_SPECS[method]
            relative = Path(spec["ckpt"]).relative_to(DEFAULT_CKPT_DIR)
            ckpt_path = self.ckpt_dir / relative
            kind = "crossencoder" if method == "crossencoder" else "biencoder"
            self._neural[method] = NeuralMatcher(
                kind=kind,
                ckpt_path=Path(ckpt_path),
                device=self.args.device,
                bert_override=self.args.bert_path,
            )
        return self._neural[method]

    def _threshold(self, method: str, default: float | None,
                   source: str) -> tuple[float | None, str]:
        if self.args.threshold is not None:
            return float(self.args.threshold), "cli"
        if default is None:
            return None, source
        return float(default), source

    def run(self, method: str, sentence1: str, sentence2: str) -> dict:
        """执行单一方法，返回结构化结果；异常转为 ok=False。"""
        started = time.time()
        spec = METHOD_SPECS[method]
        payload = {
            "ok": True,
            "tool": "text_similarity",
            "method": method,
            "method_label": spec["label"],
            "sentence1": sentence1,
            "sentence2": sentence2,
            "profile": self.args.profile,
        }
        try:
            if method == "edit":
                score = edit_similarity(sentence1, sentence2)
                threshold, source = self._threshold(
                    method, spec[self.args.profile], f"profile:{self.args.profile}")
                payload["extra"] = {"formula": "1 - levenshtein / max(len)"}
            elif method == "tfidf":
                matcher = self._get_tfidf()
                score = matcher.similarity(sentence1, sentence2)
                threshold, source = self._threshold(
                    method, spec[self.args.profile], f"profile:{self.args.profile}")
                payload["extra"] = matcher.extra()
            elif method == "bm25":
                matcher = self._get_bm25()
                score = matcher.similarity(sentence1, sentence2)
                threshold, source = self._threshold(
                    method, spec[self.args.profile], f"profile:{self.args.profile}")
                payload["extra"] = matcher.extra()
            elif method in ("biencoder", "biencoder_triplet", "crossencoder"):
                matcher = self._get_neural(method)
                score = matcher.similarity(sentence1, sentence2)
                threshold, source = self._threshold(
                    method, matcher.threshold, "checkpoint")
                payload["extra"] = matcher.extra()
            elif method == "llm":
                result = llm_judge(
                    sentence1, sentence2,
                    model=self.args.llm_model,
                    api_key=self.args.api_key,
                    base_url=self.args.base_url,
                )
                score = 1.0 if result["label"] == 1 else 0.0
                threshold, source = 0.5, "label"
                payload["score_kind"] = "label"
                payload["extra"] = {"model": result["model"],
                                    "raw_response": result["raw"]}
            else:  # pragma: no cover
                raise ToolError(f"未知方法：{method}")

            similar = bool(score >= threshold) if threshold is not None else False
            payload.update({
                "score": round(float(score), 6),
                "threshold": None if threshold is None else round(float(threshold), 6),
                "threshold_source": source,
                "similar": similar,
                "label": 1 if similar else 0,
                "verdict": "相似（重复）" if similar else "不相似（不重复）",
                "score_kind": payload.get("score_kind", "similarity"),
            })
        except ToolError as exc:
            payload.update({"ok": False, "error": str(exc)})
        except Exception as exc:  # 兜底：工具永远返回结构化 JSON
            payload.update({"ok": False,
                            "error": f"{type(exc).__name__}: {exc}"})
        payload["elapsed_ms"] = round((time.time() - started) * 1000, 1)
        return payload


# ============================================================================
# 6. 多方法 / 共识
# ============================================================================

def resolve_methods(requested: str, include_llm: bool,
                    ckpt_dir: str | None = None) -> list[str]:
    requested = (requested or "auto").strip().lower().replace("-", "_")
    if requested == "auto":
        base = Path(ckpt_dir) if ckpt_dir else DEFAULT_CKPT_DIR
        ckpt = base / Path(METHOD_SPECS["crossencoder"]["ckpt"]).relative_to(DEFAULT_CKPT_DIR)
        return ["crossencoder"] if ckpt.exists() else ["bm25"]
    if requested == "all":
        methods = list(ALL_METHODS)
        if include_llm:
            methods.append("llm")
        return methods
    methods = [part.strip() for part in requested.split(",") if part.strip()]
    unknown = [m for m in methods if m not in METHOD_SPECS]
    if unknown:
        raise ToolError(
            f"未知方法 {unknown}；可选：{METHOD_ORDER + ['auto', 'all']}"
        )
    return methods


def build_consensus(results: list[dict]) -> dict:
    usable = [r for r in results if r.get("ok")]
    if not usable:
        return {"ok": False, "error": "所有方法都失败，无法投票"}
    votes = sum(1 for r in usable if r["similar"])
    n = len(usable)
    if votes * 2 > n:
        similar = True
    elif votes * 2 < n:
        similar = False
    else:  # 平票：按优先级取第一个可用方法的判断
        similar = False
        for method in CONSENSUS_PRIORITY:
            chosen = next((r for r in usable if r["method"] == method), None)
            if chosen is not None:
                similar = bool(chosen["similar"])
                break
    return {
        "ok": True,
        "method": "majority_vote",
        "similar": similar,
        "label": 1 if similar else 0,
        "verdict": "相似（重复）" if similar else "不相似（不重复）",
        "votes": votes,
        "n_methods": n,
        "agreement": round(votes / n, 4),
        "tie_break": "priority" if votes * 2 == n else None,
    }


# ============================================================================
# 7. CLI 输出
# ============================================================================

def _force_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def print_single(result: dict) -> None:
    if not result.get("ok"):
        print(f"[失败] {result.get('error')}", file=sys.stderr)
        return
    print(f"句子1：{result['sentence1']}")
    print(f"句子2：{result['sentence2']}")
    print(f"方法  ：{result['method_label']}（{result['method']}）")
    print(f"分数  ：{result['score']:.6f}    阈值：{result['threshold']:.6f}"
          f"（{result['threshold_source']}）")
    print(f"判定  ：{result['verdict']}")
    print(f"耗时  ：{result['elapsed_ms'] / 1000:.2f}s")


def print_all(result: dict) -> None:
    if not result.get("ok"):
        print(f"[失败] {result.get('error')}", file=sys.stderr)
        return
    print(f"句子1：{result['sentence1']}")
    print(f"句子2：{result['sentence2']}")
    print("-" * 78)
    print(f"{'方法':<24}{'分数':>10}{'阈值':>10}  {'判定'}")
    for item in result["results"]:
        if not item.get("ok"):
            print(f"{item['method_label']:<24}{'-':>10}{'-':>10}  失败：{item.get('error')}")
            continue
        print(f"{item['method_label']:<24}{item['score']:>10.4f}"
              f"{item['threshold']:>10.4f}  {item['verdict']}")
    consensus = result["consensus"]
    print("-" * 78)
    print(f"投票  ：{consensus['votes']}/{consensus['n_methods']} 判相似"
          f"（agreement={consensus['agreement']:.2f}）")
    print(f"结论  ：{consensus['verdict']}")
    print(f"耗时  ：{result['elapsed_ms'] / 1000:.2f}s")


def list_methods(engine_args: argparse.Namespace, as_json: bool) -> int:
    data_ok = (Path(engine_args.data_dir) / "train_sample_10k.jsonl").exists()
    rows = []
    for method in METHOD_ORDER:
        spec = METHOD_SPECS[method]
        if "ckpt" in spec:
            relative = Path(spec["ckpt"]).relative_to(DEFAULT_CKPT_DIR)
            ckpt = Path(engine_args.ckpt_dir) / relative
            available = ckpt.exists()
            reason = "" if available else f"缺少 {ckpt}"
        elif method == "llm":
            available = bool(_env_or_registry("DEEPSEEK_API_KEY"))
            reason = "" if available else "未设置 DEEPSEEK_API_KEY"
        else:
            available = data_ok
            reason = "" if available else "缺少训练语料"
        rows.append({
            "method": method,
            "label": spec["label"],
            "family": spec["family"],
            "available": available,
            "reason": reason,
            "description": spec["desc"],
        })
    if as_json:
        print(json.dumps({"ok": True, "tool": "text_similarity",
                          "methods": rows}, ensure_ascii=False, indent=2))
        return 0
    print(f"{'方法':<22}{'类型':<12}{'可用':<6}说明")
    print("-" * 100)
    for row in rows:
        flag = "是" if row["available"] else "否"
        print(f"{row['method']:<22}{row['family']:<12}{flag:<6}{row['description']}")
        if not row["available"]:
            print(f"{'':<22}{'':<12}{'':<6}└─ {row['reason']}")
    return 0


# ============================================================================
# 8. 自检与主入口
# ============================================================================

SELF_TEST_CASES = [
    ("怎么改卡还款", "怎样变更还款卡", "语义应相似"),
    ("我要还款", "怎么还款", "语义应相似"),
    ("我要还款", "今天天气不错", "语义应不相似"),
    ("一般电话确认多久会打？", "一般多久接贷成功", "原始标注为 0，但语义接近"),
]


def run_self_test(engine: SimilarityEngine, method: str) -> int:
    """冒烟自检：只检查工具能否正常返回结构化结果，不评判方法本身准不准。"""
    print(f"自检方法：{method}（{METHOD_SPECS[method]['label']}）")
    print("-" * 78)
    all_ok = True
    for sentence1, sentence2, note in SELF_TEST_CASES:
        result = engine.run(method, sentence1, sentence2)
        if not result.get("ok"):
            print(f"[FAIL] {sentence1} | {sentence2} -> {result.get('error')}")
            all_ok = False
            continue
        print(f"[OK] {sentence1} | {sentence2} -> "
              f"score={result['score']:.4f} 判定={result['verdict']}（{note}）")
    print("-" * 78)
    print("自检完成（仅验证工具可正常返回；词面方法与语义判断可能不一致）")
    return 0 if all_ok else 1


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CLI 文本相似度 / 去重工具（支持多种方法）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--s1", default="", help="句子 1")
    parser.add_argument("--s2", default="", help="句子 2")
    parser.add_argument("--method", default="auto",
                        help="edit/tfidf/bm25/biencoder/biencoder_triplet/"
                             "crossencoder/llm/auto/all，或逗号分隔的组合")
    parser.add_argument("--threshold", default=None, type=float,
                        help="手动覆盖判定阈值（仅单一方法）")
    parser.add_argument("--profile", default="dedup", choices=["dedup", "report"],
                        help="词面方法的阈值口径：dedup=去重 precision≈0.8；"
                             "report=result.md 原始阈值")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR),
                        help="week8 data 目录（TF-IDF/BM25 拟合语料）")
    parser.add_argument("--ckpt-dir", default=str(DEFAULT_CKPT_DIR),
                        help="week8 outputs 目录（神经模型 checkpoint）")
    parser.add_argument("--bert-path", default=None,
                        help="bert-base-chinese 路径（默认从 checkpoint/项目推断）")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"],
                        help="神经模型运行设备")
    parser.add_argument("--include-llm", action="store_true",
                        help="--method all 时也调用 DeepSeek（会产生 API 费用）")
    parser.add_argument("--llm-model", default=None,
                        help="LLM 方法使用的模型（默认 DEEPSEEK_MODEL_FLASH）")
    parser.add_argument("--api-key", default=None, help="DeepSeek API key（默认读环境变量）")
    parser.add_argument("--base-url", default=None, help="DeepSeek base URL")
    parser.add_argument("--json", action="store_true", help="只输出 JSON")
    parser.add_argument("--list-methods", action="store_true", help="列出方法及可用性")
    parser.add_argument("--self-test", action="store_true", help="运行内置样例自检")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    _force_utf8()

    if args.list_methods:
        return list_methods(args, args.json)

    if args.self_test:
        method = "edit" if args.method == "auto" else args.method
        if method not in METHOD_SPECS:
            print(json.dumps({"ok": False, "error": f"未知方法：{method}"},
                             ensure_ascii=False), file=sys.stderr)
            return 2
        return run_self_test(SimilarityEngine(args), method)

    if not args.s1.strip() or not args.s2.strip():
        payload = {"ok": False, "tool": "text_similarity",
                   "error": "必须同时提供 --s1 和 --s2（非空）"}
        print(json.dumps(payload, ensure_ascii=False) if args.json
              else payload["error"], file=sys.stderr if not args.json else sys.stdout)
        return 2

    try:
        methods = resolve_methods(args.method, args.include_llm, args.ckpt_dir)
    except ToolError as exc:
        payload = {"ok": False, "tool": "text_similarity", "error": str(exc)}
        print(json.dumps(payload, ensure_ascii=False), file=sys.stdout)
        return 2

    if args.threshold is not None and len(methods) > 1:
        payload = {"ok": False, "tool": "text_similarity",
                   "error": "--threshold 只能配合单一方法使用"}
        print(json.dumps(payload, ensure_ascii=False), file=sys.stdout)
        return 2

    engine = SimilarityEngine(args)
    started = time.time()
    if len(methods) == 1:
        result = engine.run(methods[0], args.s1, args.s2)
        result["requested_method"] = args.method
        result["elapsed_ms"] = round((time.time() - started) * 1000, 1)
        if args.json:
            print(json.dumps(result, ensure_ascii=False))
        else:
            print_single(result)
        return 0 if result.get("ok") else 1

    results = [engine.run(method, args.s1, args.s2) for method in methods]
    consensus = build_consensus(results)
    payload = {
        "ok": any(item.get("ok") for item in results),
        "tool": "text_similarity",
        "method": "all" if args.method.strip().lower() == "all" else ",".join(methods),
        "method_label": "多方法投票",
        "methods": methods,
        "sentence1": args.s1,
        "sentence2": args.s2,
        "profile": args.profile,
        "results": results,
        "consensus": consensus,
        "similar": consensus.get("similar"),
        "label": consensus.get("label"),
        "verdict": consensus.get("verdict"),
        "score": None,
        "threshold": None,
        "elapsed_ms": round((time.time() - started) * 1000, 1),
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False))
    else:
        print_all(payload)
    return 0 if payload["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
