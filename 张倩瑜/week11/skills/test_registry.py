"""
技能注册表自测：不联网。

验的是「渐进式披露」到底省没省、以及「触发」准不准：
  1. 索引层短、正文层长；
  2. 该触发的触发、不该触发的不触发；
  3. 加载是「按名取正文」，取不到返回空串而不是抛异常；
  4. Agent 自己写技能：写前查重、写后能立刻被索引到、非法名字被拒。

用法：
  python -m skills.test_registry
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import skills.registry as R  # noqa: E402

ok = 0
fail = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global ok, fail
    if cond:
        ok += 1
        print(f"  ✓ {name}")
    else:
        fail += 1
        print(f"  ✗ {name}  {detail}")


def _tokens(text: str) -> int:
    """自测用估算口径：中文按字、其余按 3 字符。只比较长短，不对外报账。"""
    if not text:
        return 0
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    other = len(text) - cjk
    return max(1, int(cjk / 1.39 + other / 2.86))


def main() -> int:
    print("[1] 索引层 vs 正文层")
    items = R.list_skills()
    check("扫到 1 个技能", len(items) == 1, str([s["name"] for s in items]))
    idx = R.index_block()
    full = sum(_tokens(s["body"]) for s in items)
    idx_tokens = _tokens(idx)
    check("索引比正文短得多", idx_tokens * 3 < full, f"索引 {idx_tokens} / 正文 {full}")
    print(f"      索引 {idx_tokens} tokens，正文合计 {full} tokens")

    print("[2] 触发")
    cases = [
        ("BlackScholesPricer 的 priceValue 里，变量 spot 从哪来？", ["risk_data_lineage"]),
        ("贷款 EAD 和 Black-Scholes 期权价格是不是同一个业务对象？", ["risk_data_lineage"]),
        ("VaR 和 Expected Shortfall 在 MAR 里分别对应哪条计量要求？", ["risk_data_lineage"]),
        ("明天这个期权组合会亏钱吗？给我一个盈亏预测。", []),
        ("今天天气怎么样", []),
    ]
    for q, expect in cases:
        got = R.match(q)
        check(f"「{q[:18]}…」→ {got or '不触发'}", got == expect, f"期望 {expect}")

    print("[3] 加载")
    body = R.load("risk_data_lineage")
    check("能取到正文", "步骤" in body and len(body) > 300, str(len(body)))
    check("取不到返回空串", R.load("no_such_skill") == "")
    block, hits = R.assemble_block("变量 spot 从哪来？")
    check("命中后正文进入注入块", hits == ["risk_data_lineage"] and "【技能正文：risk_data_lineage】" in block)
    idle, idle_hits = R.assemble_block("今天天气怎么样")
    check("未命中只保留索引", idle_hits == [] and "【技能正文：" not in idle and "risk_data_lineage" in idle)

    print("[4] Agent 自己的写入")
    tmp = Path(tempfile.mkdtemp(prefix="skilltest_"))
    orig = R.SKILLS_DIR
    R.SKILLS_DIR = tmp
    try:
        (tmp / "demo_skill").mkdir()
        (tmp / "demo_skill" / "SKILL.md").write_text(
            "---\nname: demo_skill\ndescription: 演示用\nwhen_to_use: 演示 测试\n---\n\n正文\n",
            encoding="utf-8")
        r = R.propose("new_skill", "新技能", "用户说新需求", "## 步骤\n1. 做事")
        check("写入成功", r.get("ok") is True, str(r))
        check("写后立刻出现在索引里", "new_skill" in R.index_block())
        r2 = R.propose("new_skill", "又写一次", "重复", "x")
        check("同名被拒（防膨胀）", r2.get("ok") is False and "已存在" in r2.get("reason", ""), str(r2))
        r3 = R.propose("Bad-Name", "非法", "x", "y")
        check("非法名字被拒", r3.get("ok") is False, str(r3))
    finally:
        R.SKILLS_DIR = orig
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"\n结果：{ok} 通过 / {fail} 失败")
    return 1 if fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
