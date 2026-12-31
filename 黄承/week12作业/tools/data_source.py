"""
离线数据源：把 data/research_data.json 读进来，提供按代码/简称取数的小工具。

为什么用离线数据而不是联网行情/新闻接口：
  本讲的重点是「派发 subagent 的协作机制」，不是数据获取。数据一旦联网，
  演示就会受网络与限频影响、且结果不稳定（同一道题今天过明天不过）。
  用一份固定的示例数据，能把注意力放回 harness 本身，也让自测完全可复现。
"""

from __future__ import annotations

import json
from pathlib import Path

_DATA = Path(__file__).resolve().parents[1] / "data" / "research_data.json"

_cache: dict | None = None


def db() -> dict:
    global _cache
    if _cache is None:
        _cache = json.loads(_DATA.read_text(encoding="utf-8"))
    return _cache


def resolve_symbol(raw: str) -> str | None:
    """把简称 / 别名 / 代码 归一到 6 位代码。认不出来返回 None。

    模型很爱直接传「海康威视」这种简称，与其让它失败，不如在这里兜住。
    """
    key = (raw or "").strip()
    if not key:
        return None
    for c in db()["companies"]:
        if key == c["symbol"] or key == c["name"] or key in c.get("aliases", []):
            return c["symbol"]
    # 纯数字也允许（去掉可能的市场前缀）
    low = key.lower()
    if low[:2] in ("sh", "sz") and low[2:].isdigit():
        key = low[2:]
    if key.isdigit():
        for c in db()["companies"]:
            if c["symbol"] == key:
                return c["symbol"]
    return None


def company_name(symbol: str) -> str:
    for c in db()["companies"]:
        if c["symbol"] == symbol:
            return c["name"]
    return symbol


def known_names() -> str:
    return "、".join(f"{c['name']}({c['symbol']})" for c in db()["companies"])
