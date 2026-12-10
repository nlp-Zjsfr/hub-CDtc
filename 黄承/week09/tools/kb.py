"""
知识库工具：把「一句话最像知识库里哪几条」变成确定性操作。

三个工具都在这个文件里，因为它们共享同一份知识库与同一套句向量索引：
  - search_kb           语义检索（BiEncoder 向量检索，体现「可预计算向量」的优势）
  - get_kb_entry        按 id 读取条目正文（配合上面的两步编排）
  - list_kb_categories  列出知识库分类概览（回答「你们都有哪些主题」）
"""

import json
import time
from pathlib import Path

from . import messages, matcher

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
_FAQ_PATH = DATA_DIR / "faq.json"

_CLIP = 56          # 单条候选在返回里保留的字符数：返回内容是提示词，长度要有纪律
MAX_TOP_K = 20

_faq: list[dict] | None = None
_faq_emb = None      # 知识库条目向量缓存（只在第一次检索时编码一次）


def _load_faq() -> list[dict]:
    global _faq
    if _faq is None:
        _faq = json.loads(_FAQ_PATH.read_text(encoding="utf-8"))
    return _faq


def _entry_index() -> dict[str, dict]:
    return {e["id"].upper(): e for e in _load_faq()}


def _clip(text: object, limit: int = _CLIP) -> str:
    t = str(text or "").replace("\n", " ").strip()
    return t if len(t) <= limit else t[: limit - 1] + "…"


def _ensure_index():
    """
    知识库向量只编码一次并缓存 —— 这正是 BiEncoder 相对 CrossEncoder 的核心优势：
    N 条条目只编码一次，之后每次查询只编码 query，复杂度从 O(N·L) 降到 O(L)+O(N)。
    """
    global _faq_emb
    faq = _load_faq()
    if _faq_emb is None and faq:
        _faq_emb = matcher.encode([e["question"] for e in faq])
    return faq, _faq_emb


def _model_failure(tool: str, err: Exception) -> dict:
    """模型不可用时给出可操作的提示，而不是静默返回空。"""
    return {"ok": False, "content": messages.fail_block(
        "知识库",
        f"本地语义模型不可用（{type(err).__name__}: {err}）。",
        next_steps=[
            "确认环境已装 torch 与 transformers（pip install torch transformers）",
            f"确认 checkpoint 存在：{matcher.ckpt_path()}；或设环境变量 KB_MODEL_CKPT 指向正确的 .pt",
            "这是「工具跑不起来」，不代表知识库里没有相关条目，不要据此编造答案",
        ],
    ), "error_type": "exec_error", "latency_ms": 0, "data": None}


def search_kb(query: str, top_k: int = 5) -> dict:
    """
    语义检索知识库：返回与 query 最相近的前 top_k 条 FAQ（含相似度分数与是否达阈值）。

    返回的 content 是给模型读的提示词：带条目 id、分数、阈值口径与命中条数，
    并明确区分「算不出来」（模型不可用）与「算出来但没有一条像」。
    """
    t0 = time.perf_counter()
    result = {"ok": False, "content": "", "error_type": None, "latency_ms": 0, "data": None}

    query = (query or "").strip() if isinstance(query, str) else str(query or "").strip()
    if not query:
        result["error_type"] = "exec_error"
        result["content"] = messages.param_block(
            "search_kb", "query", "非空字符串", query, example='query="退款多久到账"',
        )
        return result

    try:
        faq, faq_emb = _ensure_index()
        if not faq:
            result["error_type"] = "empty"
            result["content"] = messages.empty_block(
                "知识库", "任何知识库条目", ["知识库文件为空"],
                ["确认 data/faq.json 已正确放置"],
            )
            return result

        import torch  # 由 matcher 保证已安装
        q = matcher.encode([query])                  # [1, H]
        scores = (faq_emb @ q[0]).tolist()           # 归一化后点积 == 余弦相似度
        threshold = matcher.cfg()["threshold"]
        label = matcher.cfg()["label"]
    except Exception as e:
        return _model_failure("search_kb", e)

    ranked = sorted(range(len(faq)), key=lambda i: scores[i], reverse=True)
    k = max(1, min(int(top_k or 5), MAX_TOP_K, len(faq)))
    top = ranked[:k]

    lines = []
    for rank, i in enumerate(top, 1):
        score = float(scores[i])
        verdict = "相似" if score >= threshold else "不相似"
        lines.append(f"{rank}. {messages.num(score)}（{verdict}）[{faq[i]['id']}] {_clip(faq[i]['question'])}")

    n_match = sum(1 for s in scores if s >= threshold)
    notes = [
        f"判定阈值 {messages.num(threshold)}（训练时在验证集上搜得）：{n_match}/{len(faq)} 条达到阈值。",
        "如需完整答案，请用 get_kb_entry 按上面的条目 id 读取正文；回答时引用条目原文，不要改写。",
    ]
    if n_match == 0:
        notes.append("没有任何条目达到阈值——如实说明知识库里没有直接匹配的内容，不要硬凑一条。")

    result.update(
        ok=True,
        latency_ms=int((time.perf_counter() - t0) * 1000),
        data={
            "model": label,
            "threshold": threshold,
            "n_entries": len(faq),
            "results": [
                {"rank": rank, "id": faq[i]["id"], "category": faq[i]["category"],
                 "question": faq[i]["question"], "score": round(float(scores[i]), 4),
                 "is_match": bool(scores[i] >= threshold)}
                for rank, i in enumerate(top, 1)
            ],
        },
        content=messages.ok_block(
            "知识库检索",
            f"「{_clip(query, 30)}」在 {len(faq)} 条 FAQ 中的语义相似度（降序，取前 {k} 条）",
            lines=lines,
            source=f"本地 BiEncoder 模型 {label}",
            as_of=messages.now_str(),
            note="\n".join(notes),
        ),
    )
    return result


def get_kb_entry(entry_id: str) -> dict:
    """按条目 id 读取 FAQ 正文（配合 search_kb 的两步编排：先检索、再取正文）。"""
    t0 = time.perf_counter()
    result = {"ok": False, "content": "", "error_type": None, "latency_ms": 0, "data": None}

    key = (entry_id or "").strip().upper() if isinstance(entry_id, str) else str(entry_id or "").strip().upper()
    if not key:
        result["error_type"] = "exec_error"
        result["content"] = messages.param_block(
            "get_kb_entry", "entry_id", "形如 FAQ-001 的条目 id", entry_id, example='entry_id="FAQ-009"',
        )
        return result

    idx = _entry_index()
    entry = idx.get(key)
    if entry is None:
        sample = "、".join(list(idx.keys())[:5])
        result["error_type"] = "empty"
        result["content"] = messages.empty_block(
            "知识库", f"id 为 {entry_id} 的条目",
            ["该 id 不存在（id 区分大小写前的形态，请确认拼写）"],
            [f"先用 search_kb 检索，拿到正确的条目 id 再取正文；现有 id 例如：{sample}"],
        )
        return result

    result.update(
        ok=True,
        latency_ms=int((time.perf_counter() - t0) * 1000),
        data=entry,
        content=messages.ok_block(
            "知识库条目",
            f"[{entry['id']}] {entry['question']}",
            items=[f"分类：{entry['category']}"],
            lines=["正文：" + entry["answer"]],
            source="本地知识库 FAQ",
        ),
    )
    return result


def list_kb_categories() -> dict:
    """列出知识库的分类概览：每个分类下有多少条、标题示例。用于「你们都能解答哪些问题」。"""
    t0 = time.perf_counter()
    faq = _load_faq()

    by_cat: dict[str, list[dict]] = {}
    for e in faq:
        by_cat.setdefault(e["category"], []).append(e)

    lines = []
    for cat in sorted(by_cat):
        entries = by_cat[cat]
        titles = "、".join(e["question"] for e in entries[:3])
        more = "…" if len(entries) > 3 else ""
        lines.append(f"· {cat}（{len(entries)} 条）：{titles}{more}")

    return {
        "ok": True,
        "latency_ms": int((time.perf_counter() - t0) * 1000),
        "error_type": None,
        "data": {
            "n_categories": len(by_cat),
            "n_entries": len(faq),
            "categories": {c: len(v) for c, v in by_cat.items()},
        },
        "content": messages.ok_block(
            "知识库概览",
            f"共 {len(by_cat)} 个分类 / {len(faq)} 条 FAQ",
            lines=lines,
            source="本地知识库 FAQ",
            note="需要具体答案时，用 search_kb 检索后取最相关条目。",
        ),
    }
