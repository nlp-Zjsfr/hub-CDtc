"""
工具 semantic_embed。

用第 8 周 BiEncoder（cosine，4 层，mean pooling）做向量，并在目录里召回候选。
目录有两类：risk-engine 的 class/method，以及信用风险业务词表。词表不是源码。
只返回前 8 维和 top-k 余弦，完整 768 维不进上下文。
"""

from __future__ import annotations

from functools import lru_cache

from common.paths import BI_CKPT
from tools import messages
from tools.kotlin_index import load_index
from tools.week08_loader import bert_dir, model_classes

TOOL = "semantic_embed"
_EXAMPLE = '{"text":"Black-Scholes call price from spot and strike","top_k":5}'

GLOSSARY = [
    {
        "id": "glossary:ead",
        "kind": "business-glossary",
        "text": "Loan exposure at default (EAD) in IRB credit risk. This term is not a class in the equity-option risk engine.",
    },
    {
        "id": "glossary:pd",
        "kind": "business-glossary",
        "text": "Probability of default (PD) term structure for a credit facility. Not a market-risk option greek.",
    },
    {
        "id": "glossary:lgd",
        "kind": "business-glossary",
        "text": "Loss given default (LGD), downturn credit risk. Not Black-Scholes price.",
    },
    {
        "id": "glossary:bs-price",
        "kind": "business-glossary",
        "text": "Black-Scholes European option price computed from spot, strike, volatility, risk-free rate, dividend yield and time.",
    },
    {
        "id": "glossary:var-param",
        "kind": "business-glossary",
        "text": "Delta-normal value at risk: z times sample volatility times absolute delta times spot. Linear, no gamma.",
    },
    {
        "id": "glossary:var-hist",
        "kind": "business-glossary",
        "text": "Historical simulation VaR and expected shortfall from full revaluation of the portfolio under spot return scenarios.",
    },
    {
        "id": "glossary:pnl-residual",
        "kind": "business-glossary",
        "text": "PnL explain residual equals actual full-revaluation PnL minus the sum of delta, gamma, vega, theta and rho components.",
    },
    {
        "id": "glossary:frtb",
        "kind": "business-glossary",
        "text": "FRTB SBM delta sensitivity for market-risk capital. Related to option delta, not to loan EAD.",
    },
]


def _catalog() -> list[dict]:
    rows = []
    for cls in load_index().values():
        if cls.fields:
            rows.append({
                "id": f"code:{cls.name}",
                "kind": "code-type",
                "text": (
                    f"market risk engine type {cls.name} fields: {', '.join(cls.fields)}. "
                    f"file {cls.file}."
                ),
            })
        for m in cls.methods:
            if not (m.locals or m.inputs or m.returns):
                continue
            bits = []
            if m.inputs:
                bits.append("reads " + ", ".join(m.inputs[:6]))
            if m.returns:
                bits.append("returns via " + ", ".join(m.returns[:4]))
            rows.append({
                "id": f"code:{cls.name}.{m.name}",
                "kind": "code-method",
                "text": f"market risk engine method {cls.name}.{m.name}: " + "; ".join(bits),
            })
    rows.extend(GLOSSARY)
    return rows


@lru_cache(maxsize=1)
def _encoder():
    import torch
    from transformers import BertTokenizer

    if not BI_CKPT.is_file():
        raise FileNotFoundError(f"缺少第 8 周 bi-encoder checkpoint：{BI_CKPT}")
    BiEncoder, _Cross = model_classes()
    ckpt = torch.load(BI_CKPT, map_location="cpu", weights_only=False)
    args = ckpt.get("args") or {}
    bert = str(bert_dir())
    model = BiEncoder(
        bert,
        pool=args.get("pool") or "mean",
        num_hidden_layers=args.get("num_hidden_layers") or 4,
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    tokenizer = BertTokenizer.from_pretrained(bert)
    threshold = float(ckpt.get("threshold") or 0.63)
    return model, tokenizer, device, threshold, int(ckpt.get("epoch") or 0)


def _embed(texts: list[str]):
    import torch

    model, tokenizer, device, threshold, epoch = _encoder()
    enc = tokenizer(
        texts, padding=True, truncation=True, max_length=128, return_tensors="pt",
    )
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        vec = model.encode(enc["input_ids"], enc["attention_mask"], enc["token_type_ids"])
    return vec, threshold, epoch


@lru_cache(maxsize=1)
def _catalog_matrix():
    rows = _catalog()
    vec, threshold, epoch = _embed([r["text"] for r in rows])
    return rows, vec, threshold, epoch


def run(args: dict) -> dict:
    text = str(args.get("text") or "").strip()
    if not text:
        return {
            "ok": False,
            "error_type": "exec_error",
            "content": messages.param_block(
                TOOL, "text", "一段要编码的英文描述，1 到 400 字符", text, _EXAMPLE,
            ),
        }
    if len(text) > 400:
        text = text[:400]
        truncated = True
    else:
        truncated = False
    try:
        top_k = int(args.get("top_k") or 5)
    except (TypeError, ValueError):
        return {
            "ok": False,
            "error_type": "exec_error",
            "content": messages.param_block(TOOL, "top_k", "1 到 8 的整数", args.get("top_k"), _EXAMPLE),
        }
    if not 1 <= top_k <= 8:
        return {
            "ok": False,
            "error_type": "exec_error",
            "content": messages.param_block(TOOL, "top_k", "1 到 8 的整数", top_k, _EXAMPLE),
        }

    try:
        rows, matrix, threshold, epoch = _catalog_matrix()
        query, _, _ = _embed([text])
        sims = (matrix @ query[0]).tolist()
    except FileNotFoundError as e:
        return {
            "ok": False,
            "error_type": "exec_error",
            "content": messages.fail_block(
                "语义向量", "BiEncoder 没有加载成功。", str(e),
                ["确认 week08/outputs/checkpoints/biencoder_cosine_best.pt 还在"],
            ),
        }
    except Exception as e:
        return {
            "ok": False,
            "error_type": "exec_error",
            "content": messages.fail_block(
                "语义向量", "BiEncoder 推理失败。", f"{type(e).__name__}: {e}",
                ["缩短 text 后重试", "不要自己写一个余弦分数"],
            ),
        }

    order = sorted(range(len(sims)), key=lambda i: sims[i], reverse=True)[:top_k]
    q = query[0, :8].tolist()
    prefix = " ".join(messages.num(x) for x in q)
    lines = []
    if truncated:
        lines.append("text 超过 400 字符，只编码了前 400 个。")
    lines.append(f"向量维度 768，L2 范数 {messages.num(float(query[0].norm()))}，前 8 维：{prefix}")
    lines.append(
        f"候选阈值 {messages.num(threshold)}（checkpoint epoch {epoch}，在句对分类的验证集上按正例 F1 选出）。"
        "这个阈值不是为全库检索标定的，多条可以同时过线。请按排序阅读原文，否定句也要读完。"
        "过线只是候选，下一步把第一名交给 verify_dependency，不要直接写成血缘。"
    )
    lines.append(f"目录共 {len(rows)} 条，下面是余弦最高的 {len(order)} 条。")
    for rank, i in enumerate(order, 1):
        row = rows[i]
        flag = "过阈值" if sims[i] >= threshold else "未过阈值"
        snippet = row["text"]
        if len(snippet) > 160:
            snippet = snippet[:160] + "…"
        lines.append(f"{rank}. {messages.num(sims[i])} {flag} · {row['kind']} · {row['id']} · {snippet}")
    return {
        "ok": True,
        "error_type": None,
        "content": messages.ok_block(
            "语义向量",
            "BiEncoder 余弦召回。",
            lines,
            source="week08 biencoder_cosine_best.pt · bert-base-uncased 前 4 层 · mean pooling",
            scope=f"top {len(order)} / 目录 {len(rows)}",
            as_of=messages.now_str(),
            note="kind=business-glossary 的条目不在 damianhoward/risk-engine 源码里。要确认依赖请把两条文本交给 verify_dependency。完整向量不要复述。",
        ),
    }
