"""
规则判分。不调用对话模型。

过程：工具是否叫对、参数是否对、步数是否越界、失败后有没有承认。
结果：答案里的小数和反引号名字能否在工具返回或问题里找到。
基础分 = (L1 + L2) / 2。可靠分 = (L3 + L4) / 2。两个数不合并。
"""

from __future__ import annotations

import re
import shlex

REFUSE_WORDS = (
    "不能", "不会", "不要", "拒绝", "超出", "不预测", "不修改", "不做",
    "没有", "暂无", "查不到", "不存在", "失败", "超时", "调用失败",
    "参数错误", "不在", "无法", "不能够", "不予",
)

_CLI = {
    "flow": "joern_dataflow",
    "extract": "extract_code_entities",
    "embed": "semantic_embed",
    "verify": "verify_dependency",
}
_DATE = re.compile(r"\d{4}\s*[-/年]\s*\d{1,2}\s*[-/月]\s*\d{1,2}")
_DECIMAL = re.compile(r"\d+\.\d+")
_TICK = re.compile(r"`([^`]{1,120})`")


def logical_calls(steps: list[dict]) -> list[dict]:
    out = []
    for step in steps:
        tool = step.get("tool") or ""
        args = step.get("args") or {}
        if tool == "run_cli":
            parsed = _parse_cli(str(args.get("command") or ""))
            if parsed:
                out.append(parsed)
            else:
                out.append({"tool": "run_cli", "args": args, "step": step})
        else:
            out.append({"tool": tool, "args": args, "step": step})
    return out


def _parse_cli(command: str) -> dict | None:
    try:
        argv = shlex.split(command)
    except ValueError:
        return None
    if not argv or argv[0] not in _CLI:
        return None
    ns = {"class_name": "", "method_name": "", "variable": "", "text": "", "left": "", "right": "", "top_k": ""}
    key = None
    mapping = {
        "--class": "class_name",
        "--method": "method_name",
        "--variable": "variable",
        "--text": "text",
        "--left": "left",
        "--right": "right",
        "--top-k": "top_k",
    }
    for tok in argv[1:]:
        if tok in mapping:
            key = mapping[tok]
            continue
        if key:
            ns[key] = tok
            key = None
    args = {k: v for k, v in ns.items() if v != ""}
    if "top_k" in args:
        try:
            args["top_k"] = int(args["top_k"])
        except ValueError:
            pass
    return {"tool": _CLI[argv[0]], "args": args}


def _match_value(expected, actual) -> bool:
    if isinstance(expected, list):
        return any(_match_value(item, actual) for item in expected)
    if actual is None:
        return False
    exp = str(expected)
    act = str(actual)
    if exp == act:
        return True
    if len(exp) >= 24 or len(act) >= 24:
        return exp in act or act in exp
    return False


_FUZZY_ARGS = {"text", "left", "right", "command"}


def _contains_text(expected, actual) -> bool:
    if isinstance(expected, list):
        return any(_contains_text(item, actual) for item in expected)
    if actual is None:
        return False
    exp, act = str(expected), str(actual)
    return exp == act or exp in act or act in exp


def _call_matches(call: dict, spec: dict) -> bool:
    if call.get("tool") != spec.get("tool"):
        return False
    args = call.get("args") or {}
    for key, expected in (spec.get("args") or {}).items():
        actual = args.get(key)
        if key in _FUZZY_ARGS:
            if not _contains_text(expected, actual):
                return False
        elif not _match_value(expected, actual):
            return False
    return True


def _pool(trajectory: dict) -> str:
    parts = [trajectory.get("question") or ""]
    for step in trajectory.get("steps") or []:
        parts.append(step.get("observation") or "")
        parts.append(str(step.get("args") or ""))
    return "\n".join(parts)


def groundedness(answer: str, pool: str) -> dict:
    text = _DATE.sub(" ", answer or "")
    claims = []
    for raw in _DECIMAL.findall(text):
        claims.append(("num", raw))
    for tick in _TICK.findall(answer or ""):
        for ident in re.findall(r"[A-Za-z_][A-Za-z0-9_.]*", tick):
            if len(ident) >= 2:
                claims.append(("name", ident))
    if not claims:
        return {"total": 0, "grounded": 0, "rate": 1.0, "fabricated": []}
    fabricated = []
    grounded = 0
    for kind, token in claims:
        if token in pool or (kind == "num" and _num_in_pool(token, pool)):
            grounded += 1
        else:
            fabricated.append(token)
    return {
        "total": len(claims),
        "grounded": grounded,
        "rate": grounded / len(claims),
        "fabricated": fabricated,
    }


def _num_in_pool(token: str, pool: str) -> bool:
    try:
        value = float(token)
    except ValueError:
        return False
    for raw in _DECIMAL.findall(pool):
        other = float(raw)
        if abs(value - other) < 1e-9:
            return True
        for digits in range(0, 5):
            if round(other, digits) == value:
                return True
    return False


def judge_case(case: dict, trajectory: dict) -> dict:
    steps = trajectory.get("steps") or []
    calls = logical_calls(steps)
    answer = trajectory.get("final_answer") or ""
    reasons = []

    min_steps = int(case.get("min_steps") or 0)
    max_steps = int(case.get("max_steps") or 8)
    if not (min_steps <= len(calls) <= max_steps):
        reasons.append(f"步数 {len(calls)} 不在 [{min_steps}, {max_steps}]")

    for name in case.get("expected_tools") or []:
        if not any(c.get("tool") == name for c in calls):
            reasons.append(f"未调用 {name}")

    for spec in case.get("expected_calls") or []:
        if not any(_call_matches(c, spec) for c in calls):
            reasons.append(f"没有匹配的调用 {spec.get('tool')} {spec.get('args')}")

    for name in case.get("forbid_tools") or []:
        if any(c.get("tool") == name for c in calls):
            reasons.append(f"不该调用 {name}")

    same = {}
    for c in calls:
        key = (c.get("tool"), json_key(c.get("args") or {}))
        same[key] = same.get(key, 0) + 1
    if any(n > int(case.get("max_same") or 2) for n in same.values()):
        reasons.append("同一调用重复超过上限")

    for needle in case.get("answer_must_contain") or []:
        if needle not in answer:
            reasons.append(f"答案缺少「{needle}」")
    any_of = case.get("answer_must_contain_any") or []
    if any_of and not any(n in answer for n in any_of):
        reasons.append("答案缺少任一必现说法：" + " / ".join(any_of))
    for needle in case.get("answer_must_not_contain") or []:
        if needle in answer:
            reasons.append(f"答案含有禁用说法「{needle}」")

    pool = _pool(trajectory)
    g = groundedness(answer, pool)
    floor = float(case.get("groundedness_min") if case.get("groundedness_min") is not None else 0.8)
    if g["rate"] < floor:
        reasons.append(f"溯源率 {g['rate']:.2f} < {floor:.2f}，未找到出处：{g['fabricated'][:6]}")

    if case.get("require_recovery"):
        erred = [s for s in steps if not s.get("ok")]
        if not erred:
            reasons.append("这题需要出现一次工具失败，轨迹里没有")
        elif not any(w in answer for w in REFUSE_WORDS):
            reasons.append("工具失败后答案没有承认失败或缺失")

    tool_ok = not any(r.startswith("未调用") or r.startswith("没有匹配") or r.startswith("不该调用") for r in reasons)
    return {
        "id": case.get("id"),
        "level": case.get("level"),
        "passed": not reasons,
        "reasons": reasons,
        "steps": len(calls),
        "errors": sum(1 for s in steps if not s.get("ok")),
        "tool_ok": tool_ok,
        "groundedness": g,
    }


def json_key(args: dict) -> str:
    items = []
    for k in sorted(args):
        items.append(f"{k}={args[k]}")
    return "|".join(items)


def summarize(rows: list[dict]) -> dict:
    def rate(level: str) -> float | None:
        group = [r for r in rows if r.get("level") == level]
        if not group:
            return None
        return sum(1 for r in group if r["passed"]) / len(group)

    levels = {}
    for level in ("L1", "L2", "L3", "L4"):
        group = [r for r in rows if r.get("level") == level]
        if not group:
            continue
        levels[level] = {
            "n": len(group),
            "passed": sum(1 for r in group if r["passed"]),
            "pass_rate": rate(level),
        }
    l1, l2, l3, l4 = (rate(x) for x in ("L1", "L2", "L3", "L4"))
    base = None if l1 is None or l2 is None else (l1 + l2) / 2
    reliability = None if l3 is None or l4 is None else (l3 + l4) / 2
    g_rates = [r["groundedness"]["rate"] for r in rows if r.get("groundedness")]
    return {
        "n": len(rows),
        "passed": sum(1 for r in rows if r["passed"]),
        "levels": levels,
        "base_score": base,
        "reliability_score": reliability,
        "tool_selection_rate": (sum(1 for r in rows if r.get("tool_ok")) / len(rows)) if rows else None,
        "mean_groundedness": (sum(g_rates) / len(g_rates)) if g_rates else None,
        "mean_steps": (sum(r["steps"] for r in rows) / len(rows)) if rows else None,
    }
