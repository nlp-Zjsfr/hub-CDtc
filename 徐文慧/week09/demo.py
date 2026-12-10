"""
命令行入口。

  python demo.py "从 12.35 涨到 15.8，涨幅百分比是多少？"
  python demo.py "123456789 * 987654321" --no-tools
  python demo.py --compare
  python demo.py --selftest
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, str(Path(__file__).resolve().parent))

CASES = [
    "从 12.35 涨到 15.8，涨幅是百分之几？保留两位小数。",
    "请精确计算 123456789 * 987654321。",
    "先算 2 的 10 次方，再用这个结果除以 7，商是多少？",
    "计算 1/0。",
]


def make_printer() -> callable:
    started = time.perf_counter()

    def emit(event: dict) -> None:
        etype = event.get("type")
        if etype == "start":
            tools = ", ".join(event["tools"]) or "（无）"
            print(f"\n[模式] {event['mode']}    [工具] {tools}\n")
        elif etype == "tool_start":
            print(f"  → 第 {event['step']} 步  {event['tool']}  {event.get('args')}")
        elif etype == "step":
            s = event["step"]
            flag = "OK " if s["ok"] else f"ERR({s['error_type']})"
            body = (s["observation"] or "").replace("\n", " | ")
            print(f"    [{flag}] {s['latency_ms']:>4}ms  {body[:180]}")
        elif etype == "final":
            t = event["trajectory"]
            print(f"\n[答案] {t['final_answer']}")
            print(
                f"[统计] {t['step_count']} 步 / 失败 {t['error_count']} 次 / "
                f"{t['total_ms']}ms / token {t['total_tokens']}"
            )
            print(f"[墙钟] {int((time.perf_counter() - started) * 1000)}ms")

    return emit


def run_selftest() -> int:
    from calc_tool import calculate

    cases = [
        ("2+3*4", True, "14"),
        ("(15.8-12.35)/12.35*100", True, None),
        ("123456789*987654321", True, "121932631112635269"),
        ("2**10/7", True, None),
        ("1/0", False, None),
        ("os.system('rm')", False, None),
        ("", False, None),
        ("(1+2", False, None),
    ]
    failed = 0
    for expr, expect_ok, expect_text in cases:
        res = calculate(expr)
        ok = bool(res["ok"]) == expect_ok
        if expect_ok and expect_text:
            ok = ok and expect_text in res["content"]
        if expect_ok and expr.startswith("(15.8"):
            ok = ok and "27.935" in res["content"]
        mark = "PASS" if ok else "FAIL"
        if not ok:
            failed += 1
        print(f"  [{mark}] {expr or '(空)'} -> ok={res['ok']}  {res['content'][:80]}")
    print(f"\n自检 {len(cases) - failed}/{len(cases)} 通过")
    return 0 if failed == 0 else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="计算器 Agent 作业")
    parser.add_argument("question", nargs="?", help="要问的问题")
    parser.add_argument("--no-tools", action="store_true", help="不给计算器，让模型自己算（对照）")
    parser.add_argument("--compare", action="store_true", help="同一批题：有工具 vs 无工具")
    parser.add_argument("--selftest", action="store_true", help="只测计算器函数，不调大模型")
    parser.add_argument("--max-steps", type=int, default=6)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    if args.selftest:
        return run_selftest()

    from llm_client import LLMConfigError, get_client
    from agent import run_agent

    try:
        get_client()
    except LLMConfigError as e:
        print(f"[配置错误] {e}")
        print('  PowerShell:  $env:LLM_API_KEY = "sk-xxxx"')
        return 2

    questions = CASES if args.compare else [args.question]
    if not questions[0]:
        parser.print_help()
        print("\n示例：")
        print('  python demo.py "从 12.35 涨到 15.8，涨幅是百分之几？"')
        print("  python demo.py --compare")
        print("  python demo.py --selftest")
        return 2

    results = []
    modes = [False, True] if args.compare else [not args.no_tools]
    for q in questions:
        for use_tools in modes:
            emit = (lambda _e: None) if args.json else make_printer()
            print("=" * 60)
            print(f"问题：{q}")
            traj = run_agent(q, use_tools=use_tools, max_steps=args.max_steps, emit=emit)
            results.append(traj.to_dict())

    if args.json:
        print(json.dumps(results if len(results) > 1 else results[0], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
