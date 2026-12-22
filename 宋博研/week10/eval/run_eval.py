"""用 Claude Sonnet 跑一遍评测用例，结果写到 outputs/eval_<时间>.json。"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent import config  # noqa: E402
from agent.loop import run_agent  # noqa: E402


def judge(case: dict, answer: str, used_tools: list[str]) -> bool:
    """expect_any 任一关键词出现 + must_call_tools 都调用过。"""
    keys = case.get("expect_any") or []
    ok_kw = (not keys) or any(k.lower() in (answer or "").lower() for k in keys)
    ok_tools = all(t in used_tools for t in (case.get("must_call_tools") or []))
    return bool(ok_kw and ok_tools)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default=str(Path(__file__).with_name("cases.json")))
    ap.add_argument("--model", default=None, help=f"默认 {config.DEFAULT_MODEL}")
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--out", default=str(ROOT / "outputs"))
    args = ap.parse_args()

    cases = json.loads(Path(args.cases).read_text(encoding="utf-8"))["cases"]
    model = args.model or config.get_model()
    print(f"模型 {model} · {len(cases)} 题\n")

    rows = []
    for i, case in enumerate(cases, 1):
        t0 = time.perf_counter()
        traj = run_agent(case["question"], max_steps=args.max_steps, model=model)
        used_tools = [s.tool for s in traj.steps]
        passed = judge(case, traj.final_answer, used_tools)
        rows.append({
            "id": case["id"],
            "question": case["question"],
            "passed": passed,
            "used_tools": used_tools,
            "steps": [{"tool": s.tool, "args": s.args, "ok": s.ok, "latency_ms": s.latency_ms,
                       "observation": s.observation[:300]} for s in traj.steps],
            "answer": traj.final_answer,
            "total_ms": int((time.perf_counter() - t0) * 1000),
        })
        print(f"[{i}/{len(cases)}] {'PASS' if passed else 'FAIL'} {case['id']}  工具={used_tools}")
        print(f"    答案: {traj.final_answer[:160].replace(chr(10), ' ')}")

    n_pass = sum(1 for r in rows if r["passed"])
    payload = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model": model,
        "passed": n_pass,
        "total": len(rows),
        "results": rows,
    }
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n通过 {n_pass}/{len(rows)} → {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
