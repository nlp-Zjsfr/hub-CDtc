"""逐题跑 Agent，再用规则判分。没有对话密钥时直接退出，不编造分数。"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent_eval.judge.rule_judge import judge_case, summarize
from common.llm_client import LLMConfigError, describe_config


def _load_cases(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["cases"]


async def _run_one(question: str, mode: str, max_steps: int):
    if mode == "cli":
        from modes.cli.runner import run
    elif mode == "no_tools":
        from harness.react import NoToolProvider, run_agent
        return await run_agent(question, NoToolProvider(), max_steps=max_steps)
    else:
        from modes.function_call.runner import run
    return await run(question, max_steps=max_steps)


def _pct(value) -> str:
    if value is None:
        return "—"
    return f"{round(value * 100)}%"


def _markdown(summary: dict, rows: list[dict], mode: str) -> str:
    lines = [
        f"# Data Lineage Finder 评测 · {mode}",
        "",
        f"- 通过 {summary['passed']} / {summary['n']}",
        f"- 基础分 (L1+L2)/2：{_pct(summary['base_score'])}",
        f"- 可靠分 (L3+L4)/2：{_pct(summary['reliability_score'])}",
        f"- 工具选择率：{_pct(summary['tool_selection_rate'])}",
        f"- 平均溯源率：{_pct(summary['mean_groundedness'])}",
        f"- 平均步数：{summary['mean_steps']:.2f}" if summary.get("mean_steps") is not None else "",
        "",
        "| 级 | 通过 | 通过率 |",
        "|---|---:|---:|",
    ]
    for level, item in summary["levels"].items():
        lines.append(f"| {level} | {item['passed']} / {item['n']} | {_pct(item['pass_rate'])} |")
    lines.append("")
    lines.append("| 题 | 结果 | 步数 | 原因 |")
    lines.append("|---|---|---:|---|")
    for row in rows:
        mark = "过" if row["passed"] else "不过"
        why = "；".join(row["reasons"]) or ""
        lines.append(f"| {row['id']} | {mark} | {row['steps']} | {why} |")
    lines.append("")
    return "\n".join(line for line in lines if line is not None)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", default=str(ROOT / "agent_eval" / "dataset" / "cases_dev.json"))
    parser.add_argument("--mode", default="function_call", choices=["function_call", "cli", "no_tools"])
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    cfg = describe_config()
    if not cfg["configured"]:
        print(cfg["blocked"])
        print("评测没有跑，因此没有分数。判分器自检不需要密钥：")
        print("  python agent_eval/judge/selftest.py")
        return 2

    cases = _load_cases(Path(args.cases))
    if args.limit:
        cases = cases[: args.limit]
    rows = []
    trajectories = []
    for case in cases:
        os.environ.pop("LINEAGE_FORCE_ERROR", None)
        if case.get("force_error"):
            os.environ["LINEAGE_FORCE_ERROR"] = json.dumps(case["force_error"], ensure_ascii=False)
        print(f"== {case['id']} {case['question'][:40]}")
        try:
            traj = asyncio.run(_run_one(case["question"], args.mode, int(case.get("max_steps") or 8)))
        except LLMConfigError as e:
            print(e)
            return 2
        payload = traj.to_dict()
        row = judge_case(case, payload)
        rows.append(row)
        trajectories.append({"case": case["id"], "judge": row, "trajectory": payload})
        print("  ", "PASS" if row["passed"] else "FAIL", row["reasons"])
    os.environ.pop("LINEAGE_FORCE_ERROR", None)

    summary = summarize(rows)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = ROOT / "outputs" / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f"dev_{args.mode}_{stamp}"
    stem.with_suffix(".json").write_text(
        json.dumps({"summary": summary, "rows": trajectories}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    stem.with_suffix(".md").write_text(_markdown(summary, rows, args.mode), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"写入 {stem}.json")
    return 0 if summary["passed"] == summary["n"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
