"""
工单去重工具：把一批用户反馈里「其实是同一件事」的合并成组。

为什么值得做成工具而不是让模型自己读：
  同一批反馈两两比对是 N² 次判断，模型逐条读既慢又不稳定；
  而用句向量一次算完相似度矩阵（毫秒级）能得到**可复现**的分组。

为什么要两个阈值（自动 + 人工复核两段式）：
  自动合并错一次代价很高（两条不同的反馈被并成一条，信息就丢了）。
  所以：score>=high 直接合并；low<=score<high 进「待人工复核」；其余忽略。

为什么用并查集：相似度不传递（A 像 B、B 像 C，但 A 不像 C），
  两两配对会产生重复成员；并查集天然处理传递闭包，每条只会落进一个组。
"""

import time

from . import messages, matcher

MAX_ITEMS = 64


def _normalize(items) -> list[dict] | None:
    """归一化输入：既接受 ["文本", ...]，也接受 [{"text": ...}, ...]。None 表示不是列表。"""
    if items is None:
        return None
    if not isinstance(items, (list, tuple)):
        return None
    out = []
    for i, it in enumerate(items):
        if isinstance(it, dict):
            text = str(it.get("text", "")).strip()
        else:
            text = str(it).strip()
        if text:
            out.append({"id": str(it.get("id", i)) if isinstance(it, dict) else str(i), "text": text})
    return out


def merge_duplicates(items, threshold_high: float | None = None,
                     threshold_low: float | None = None) -> dict:
    """对一批文本做语义去重，返回分组与需要人工复核的中间地带。"""
    t0 = time.perf_counter()
    result = {"ok": False, "content": "", "error_type": None, "latency_ms": 0, "data": None}

    records = _normalize(items)
    if records is None or len(records) < 2:
        result["error_type"] = "exec_error"
        result["content"] = messages.param_block(
            "merge_duplicates", "items", "至少 2 条非空文本组成的数组", items,
            example='items=["物流一直不动", "快递好几天没更新了", "发票开错了怎么办"]',
        )
        return result

    truncated = len(records) > MAX_ITEMS
    records = records[:MAX_ITEMS]

    try:
        cfg = matcher.cfg()
        high = float(threshold_high) if threshold_high is not None else cfg["threshold"]
        low = float(threshold_low) if threshold_low is not None else max(0.0, high - 0.20)
        import torch
        embs = matcher.encode([r["text"] for r in records])
        sim_mat = (embs @ embs.T).cpu().numpy()
    except Exception as e:
        result["error_type"] = "exec_error"
        result["latency_ms"] = int((time.perf_counter() - t0) * 1000)
        result["content"] = messages.fail_block(
            "去重",
            f"本地语义模型不可用（{type(e).__name__}: {e}）。",
            next_steps=[
                "确认已装 torch / transformers，且 KB_MODEL_CKPT 指向的 checkpoint 存在",
                "这是「工具跑不起来」，不代表这批文本没有重复项，不要据此下结论",
            ],
        )
        return result

    n = len(records)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx

    needs_review = []
    for i in range(n):
        for j in range(i + 1, n):
            sim = float(sim_mat[i][j])
            if sim >= high:
                union(i, j)
            elif sim >= low:
                needs_review.append({"a": records[i]["id"], "b": records[j]["id"], "score": round(sim, 4)})

    buckets: dict[int, list[int]] = {}
    for i in range(n):
        buckets.setdefault(find(i), []).append(i)

    groups = []
    for gid, members in enumerate(sorted(buckets.values(), key=lambda m: m[0]), 1):
        groups.append({
            "group_id": f"g{gid}",
            "size": len(members),
            "members": [{"id": records[i]["id"], "text": records[i]["text"]} for i in members],
        })
    needs_review.sort(key=lambda x: x["score"], reverse=True)

    dup_groups = [g for g in groups if g["size"] > 1]
    lines = []
    for g in dup_groups:
        lines.append(f"· {g['group_id']}（{g['size']} 条）：" + " ／ ".join(m["text"] for m in g["members"]))
    if not dup_groups:
        lines.append("· 没有两条达到自动合并阈值，未发现重复。")
    if needs_review:
        lines.append("待人工复核（相似但未达自动合并阈值）：" + "；".join(
            f"{p['a']}≈{p['b']}（{messages.num(p['score'])}）" for p in needs_review[:8]))

    note = f"自动合并阈值 {messages.num(high)}，复核下限 {messages.num(low)}。"
    if truncated:
        note += f" 输入超过 {MAX_ITEMS} 条，只处理了前 {MAX_ITEMS} 条。"

    result.update(
        ok=True,
        latency_ms=int((time.perf_counter() - t0) * 1000),
        data={
            "n_items": n,
            "n_groups": len(dup_groups),
            "groups": groups,
            "needs_review": needs_review,
            "thresholds": {"high": high, "low": low},
        },
        content=messages.ok_block(
            "工单去重",
            f"{n} 条文本合并为 {len(groups)} 组，其中重复组 {len(dup_groups)} 个",
            lines=lines,
            source=f"本地 BiEncoder 模型 {cfg['label']}",
            note=note,
        ),
    )
    return result
