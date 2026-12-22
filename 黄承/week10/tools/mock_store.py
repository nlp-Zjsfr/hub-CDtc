"""
离线样例回放（mock 模式）。

为什么需要它：
  搜索/抓页打的是公开网页。教室断网、机房限流、或某个引擎临时不可用时，
  演示会直接卡死在「工具报错」。mock 让「工具会返回什么」变成确定的，
  把「Agent 怎么用工具」这件事和「现场网络好不好」解耦。

fixtures.json 不是手编的假数据，而是 record_fixtures.py 联网录下来的真实响应：
字段形状、文案、甚至当时的失败态都保持一致，离线写好的解析代码联网后不会崩。

匹配策略（从严到宽）：
  1. 参数完全一致            → 直接用
  2. 请求参数是样例的子集    → 用，并标注是近似匹配
  3. 同工具的任意样例        → 兜底，明确提示「离线无法按你的参数查询」
  都匹配不到 → 返回「离线无样例」，绝不跨实体顶替（否则等于喂假数据）。
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path

FIXTURE_PATH = Path(__file__).resolve().parent / "fixtures.json"

_cache: list[dict] | None = None


def enabled() -> bool:
    """用环境变量开启，默认关闭——交付出去不改代码就能切换。"""
    return os.getenv("TOOLS_MOCK", "").strip().lower() in {"1", "true", "yes", "on"}


def _load() -> list[dict]:
    global _cache
    if _cache is None:
        try:
            payload = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
            _cache = payload.get("fixtures", [])
        except (OSError, json.JSONDecodeError):
            _cache = []
    return _cache


def _score(fixture_args: dict, args: dict) -> int:
    if not args:
        # 模型没传可选参数（用默认值）时，任何一条同工具样例都算「近似匹配」。
        # 不加这一条的话，get_current_time() 这种「全默认参数」的调用会匹配不上，
        # 离线模式会误报「没有样例」。
        return 3
    if fixture_args == args:
        return 4
    if all(fixture_args.get(k) == v for k, v in args.items()):
        return 3
    return 0


def lookup(tool: str, args: dict) -> dict | None:
    """按评分找最合适的样例；找不到就返回 None，交给真实调用。"""
    fixtures = [f for f in _load() if f.get("tool") == tool]
    if not fixtures:
        return None

    best, best_score = None, 0
    for f in fixtures:
        s = _score(f.get("args") or {}, args)
        if s > best_score:
            best, best_score = f, s

    if best is None:
        # 有样例但参数对不上：明确说「离线查不了」，不拿别的样例糊弄
        return {
            "ok": False, "error_type": "empty", "latency_ms": 0, "data": None, "mock": True,
            "content": f"[离线样例] 样例库里没有 {tool}({args}) 对应的录制数据。"
                       f"如需真实结果，请关闭离线模式（去掉 --mock）后重试。",
        }

    result = copy.deepcopy(best.get("result") or {})
    prefix = "[离线样例]"
    if best_score == 3:
        prefix += "（近似匹配：请求参数是样例的子集）"
    elif best_score < 3:
        prefix += "（离线模式无法按你的参数查询，下面是同工具的录制样例）"

    result["content"] = prefix + "\n" + str(result.get("content", ""))
    result["latency_ms"] = 0
    result["mock"] = True
    return result


def describe() -> str:
    return f"离线样例 {len(_load())} 条（recorded fixtures）"
