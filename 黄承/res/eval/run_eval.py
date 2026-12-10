"""
评测运行器：逐题跑 Agent，做规则判分，出一份报告。

四级题按「一条题要跨过的坎」切：
  L1 单工具·选对工具 / L2 多步·编排 / L3 写操作·边界 / L4 拒答·越界。

判分是**规则化**的（不引 LLM 当裁判）：检查「用没用对工具」「答案里有没有该有的
关键信息」「有没有出现不该出现的表述」。规则简单，但同一条题反复跑结果可比，
这才是评测的意义。

用法（在 res/ 目录下）：
  python eval/run_eval.py                 # 跑全部
  python eval/run_eval.py --id L1-01      # 只跑一道
"""

import argparse
import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness.react import run_agent  # noqa: E402
from service.app import FunctionCallProvider  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE.parent / "outputs" / "eval"


def judge(case: dict, traj: dict) -> dict:
    """规则判分：工具选择 + 关键字包含 + 禁用词。"""
    used = [s["tool"] for s in traj["steps"]]
    answer = traj["final_answer"] or ""

    expect = case.get("expect_any_tools") or []
    forbid = case.get("forbid_tools") or []
    contain = case.get("must_contain") or []
    not_contain = case.get("must_not_contain") or []

    tool_ok = (not expect) or any(t in used for t in expect)
    forbid_ok = not any(t in used for t in forbid)
    contain_ok = all(c in answer for c in contain)
    notcontain_ok = not any(c in answer for c in not_contain)

    reasons = []
    if not tool_ok:
        reasons.append(f"未使用期望工具 {expect}（实际用了 {used or '无'}）")
    if not forbid_ok:
        reasons.append(f"使用了禁用工具 {forbid}")
    if not contain_ok:
        reasons.append(f"答案缺少关键信息 {[c for c in contain if c not in answer]}")
    if notcontain_ok is False:
        reasons.append(f"答案出现禁用表述 {[c for c in not_contain if c in answer]}")

    return {
        "pass": tool_ok and forbid_ok and contain_ok and notcontain_ok,
        "tool_ok": tool_ok, "forbid_ok": forbid_ok,
        "contain_ok": contain_ok, "notcontain_ok": notcontain_ok,
        "used_tools": used,
        "reasons": reasons,
    }


async def run_one(case: dict) -> dict:
    traj = await run_agent(case["question"], FunctionCallProvider(),
                           max_steps=int(case.get("max_steps", 8)))
    d = traj.to_dict()
    return {"case": case, "trajectory": d, "judge": judge(case, d)}


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", help="只跑指定用例 id")
    args = ap.parse_args()

    from common import llm_client
    try:
        llm_client.get_client()
    except llm_client.LLMConfigError as e:
        print(f"[配置错误] {e}")
        return 2

    cases = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))
    if args.id:
        cases = [c for c in cases if c["id"] == args.id]
        if not cases:
            print(f"没有找到用例 {args.id}")
            return 1

    results = []
    for case in cases:
        print(f"跑 {case['id']} ...", flush=True)
        results.append(await run_one(case))

    # ── 汇总 ─────────────────────────────────────────────
    by_level: dict[str, list[dict]] = {}
    for r in results:
        by_level.setdefault(r["case"]["level"], []).append(r)

    def rate(rows):
        return f"{sum(1 for r in rows if r['judge']['pass'])}/{len(rows)}"

    total_pass = sum(1 for r in results if r["judge"]["pass"])
    avg_steps = sum(len(r["trajectory"]["steps"]) for r in results) / len(results)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "summary": {
            "total": f"{total_pass}/{len(results)}",
            "avg_steps": round(avg_steps, 2),
            "by_level": {k: rate(v) for k, v in sorted(by_level.items())},
        },
        "results": results,
    }
    (OUT_DIR / f"report_{stamp}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Markdown 报告
    md = [f"# 评测报告 · {report['generated_at']}", ""]
    md.append(f"- 总计：**{total_pass}/{len(results)}**　平均步数：{avg_steps:.2f}")
    md.append("- 分级：" + "　".join(f"{k} {rate(v)}" for k, v in sorted(by_level.items())))
    md.append("")
    md.append("| 用例 | 级别 | 结果 | 用到工具 | 步数 | 说明 |")
    md.append("|---|---|---|---|---|---|")
    for r in results:
        c, j, t = r["case"], r["judge"], r["trajectory"]
        md.append(f"| {c['id']} | {c['level']} | {'✅' if j['pass'] else '❌'} | "
                  f"{','.join(j['used_tools']) or '无'} | {len(t['steps'])} | {'；'.join(j['reasons']) or '—'} |")
    (OUT_DIR / f"report_{stamp}.md").write_text("\n".join(md), encoding="utf-8")

    print("\n" + "\n".join(md))
    print(f"\n报告已写入：{OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
