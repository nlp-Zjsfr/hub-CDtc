"""
意图识别工具：把用户这句话归到最接近的客服意图。

这属于「分类路由」场景：知识库检索回答「问的是什么内容」，
意图识别回答「这件事该走哪条处理链路」（退款 / 物流 / 发票 / 投诉…）。

实现方式与知识库检索同源：把每个意图下的若干「标准问法」编码，取该意图下
与用户问题最相近的那条作为该意图的得分，再在意图之间排序。
"""

import json
import time
from pathlib import Path

from . import messages, matcher

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
_INTENT_PATH = DATA_DIR / "intents.json"

_intents: list[dict] | None = None
_utt_emb = None            # 所有标准问法的向量缓存
_utt_owner: list[tuple[str, str]] | None = None   # 与 _utt_emb 一一对应：(intent_key, 标准问法)


def _load_intents() -> list[dict]:
    global _intents
    if _intents is None:
        _intents = json.loads(_INTENT_PATH.read_text(encoding="utf-8"))
    return _intents


def _ensure_index():
    global _utt_emb, _utt_owner
    intents = _load_intents()
    if _utt_emb is None and intents:
        owner: list[tuple[str, str]] = []
        texts: list[str] = []
        for it in intents:
            for u in it["utterances"]:
                owner.append((it["intent"], u))
                texts.append(u)
        _utt_emb = matcher.encode(texts)
        _utt_owner = owner
    return intents, _utt_emb, _utt_owner


def classify_intent(question: str) -> dict:
    """
    返回最可能的客服意图（含分数与是否达阈值），并给出候选排行。

    只做「归到哪一类」，不解决具体问题；后续通常接知识库检索或建单。
    """
    t0 = time.perf_counter()
    result = {"ok": False, "content": "", "error_type": None, "latency_ms": 0, "data": None}

    question = (question or "").strip() if isinstance(question, str) else str(question or "").strip()
    if not question:
        result["error_type"] = "exec_error"
        result["content"] = messages.param_block(
            "classify_intent", "question", "非空字符串", question, example='question="钱什么时候退回来"',
        )
        return result

    try:
        intents, utt_emb, owner = _ensure_index()
        if not intents:
            result["error_type"] = "empty"
            result["content"] = messages.empty_block(
                "意图", "任何意图定义", ["intents.json 为空"],
                ["确认 data/intents.json 已正确放置"],
            )
            return result
        q = matcher.encode([question])
        sims = (utt_emb @ q[0]).tolist()
        threshold = matcher.cfg()["threshold"]
    except Exception as e:
        result["error_type"] = "exec_error"
        result["latency_ms"] = int((time.perf_counter() - t0) * 1000)
        result["content"] = messages.fail_block(
            "意图",
            f"本地语义模型不可用（{type(e).__name__}: {e}）。",
            next_steps=[
                "确认已装 torch / transformers，且 KB_MODEL_CKPT 指向的 checkpoint 存在",
                "这是「工具跑不起来」，不代表无法判断意图，不要据此编造分类结论",
            ],
        )
        return result

    # 每个意图取「该意图下最像的一条标准问法」作为得分
    best: dict[str, tuple[float, str]] = {}
    for (intent_key, utt), s in zip(owner, sims):
        s = float(s)
        if intent_key not in best or s > best[intent_key][0]:
            best[intent_key] = (s, utt)

    name_of = {it["intent"]: it["name"] for it in intents}
    ranked = sorted(best.items(), key=lambda kv: kv[1][0], reverse=True)

    lines = [
        f"{rank}. {messages.num(score)}（{'命中' if score >= threshold else '低于阈值'}）"
        f"{name_of.get(key, key)}　最像：{utt}"
        for rank, (key, (score, utt)) in enumerate(ranked, 1)
    ]
    top_key, (top_score, top_utt) = ranked[0]
    hit = top_score >= threshold

    note = f"判定阈值 {messages.num(threshold)}。"
    if not hit:
        note += "最高分低于阈值：意图不明确，建议追问澄清或转人工，不要硬归到某一类。"

    result.update(
        ok=True,
        latency_ms=int((time.perf_counter() - t0) * 1000),
        data={
            "intent": top_key if hit else None,
            "intent_name": name_of.get(top_key),
            "score": round(top_score, 4),
            "is_match": hit,
            "threshold": threshold,
            "ranked": [
                {"intent": k, "name": name_of.get(k), "score": round(s, 4), "closest": u}
                for k, (s, u) in ranked
            ],
        },
        content=messages.ok_block(
            "意图识别",
            f"「{question[:30]}」最接近的意图：{name_of.get(top_key) if hit else '（不明确）'}",
            lines=lines,
            source=f"本地 BiEncoder 模型 {matcher.cfg()['label']}",
            note=note,
        ),
    )
    return result
