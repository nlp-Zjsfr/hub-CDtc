"""
命令行入口。

  python demo.py "今天 DeepSeek API 有什么联网搜索能力？"
  python demo.py "100 英里等于多少公里？"
  python demo.py --no-tools "……"          # 对照：不给工具
  python demo.py --selftest               # 不调模型：单位换算 + 路由
  python demo.py --selftest --live-search # 额外打一枪 DeepSeek Search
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


def make_printer():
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
            print(f"    [{flag}] {s['latency_ms']:>4}ms  {body[:220]}")
        elif etype == "final":
            t = event["trajectory"]
            print(f"\n[答案] {t['final_answer']}")
            print(
                f"[统计] {t['step_count']} 步 / 失败 {t['error_count']} 次 / "
                f"{t['total_ms']}ms / token {t['total_tokens']}"
            )
            print(f"[墙钟] {int((time.perf_counter() - started) * 1000)}ms")

    return emit


def run_selftest(live_search: bool = False) -> int:
    from registry import dispatch, tool_names
    from unit_tool import unit_convert

    print(f"已注册工具：{', '.join(tool_names())}")
    failed = 0

    unit_cases = [
        (100, "mi", "km", True, "160.934"),
        (32, "F", "C", True, "0"),
        (1, "kg", "g", True, "1000"),
        (1, "mi", "kg", False, None),
        ("x", "m", "km", False, None),
    ]
    print("\n== unit_convert ==")
    for value, frm, to, expect_ok, expect_text in unit_cases:
        res = unit_convert(value, frm, to)
        ok = bool(res["ok"]) == expect_ok
        if expect_ok and expect_text:
            ok = ok and expect_text in res["content"]
        mark = "PASS" if ok else "FAIL"
        if not ok:
            failed += 1
        label = f"{value} {frm}->{to}"
        print(f"  [{mark}] {label} -> ok={res['ok']}  {res['content'][:90]}")

    print("\n== dispatch 路由 ==")
    unknown = dispatch("no_such_tool", {})
    ok = (not unknown["ok"]) and "没有名为" in unknown["content"]
    mark = "PASS" if ok else "FAIL"
    if not ok:
        failed += 1
    print(f"  [{mark}] 未知工具 -> {unknown['content'][:80]}")

    empty_search = dispatch("web_search", {"query": ""})
    ok = not empty_search["ok"]
    mark = "PASS" if ok else "FAIL"
    if not ok:
        failed += 1
    print(f"  [{mark}] web_search 空 query -> ok={empty_search['ok']}")

    bad_fetch = dispatch("fetch_url", {"url": "not-a-url"})
    ok = not bad_fetch["ok"]
    mark = "PASS" if ok else "FAIL"
    if not ok:
        failed += 1
    print(f"  [{mark}] fetch_url 非法 URL -> ok={bad_fetch['ok']}")

    if live_search:
        print("\n== live DeepSeek Search ==")
        from llm_client import LLMConfigError, get_client

        try:
            get_client()
        except LLMConfigError as e:
            print(f"  [FAIL] {e}")
            failed += 1
        else:
            res = dispatch("web_search", {"query": "DeepSeek API web search", "count": 2})
            mark = "PASS" if res["ok"] else "FAIL"
            if not res["ok"]:
                failed += 1
            print(f"  [{mark}] {res['content'][:200].replace(chr(10), ' | ')}")

    total = len(unit_cases) + 3 + (1 if live_search else 0)
    print(f"\n自检 {total - failed}/{total} 通过")
    return 0 if failed == 0 else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="联网搜索 Agent 作业")
    parser.add_argument("question", nargs="?", help="要问的问题")
    parser.add_argument("--no-tools", action="store_true", help="不给工具（对照）")
    parser.add_argument("--selftest", action="store_true", help="本地自检，默认不调搜索 API")
    parser.add_argument(
        "--live-search",
        action="store_true",
        help="配合 --selftest：真打一枪 DeepSeek Search",
    )
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    if args.selftest:
        return run_selftest(live_search=args.live_search)

    from agent import run_agent
    from llm_client import LLMConfigError, get_client

    try:
        get_client()
    except LLMConfigError as e:
        print(f"[配置错误] {e}")
        print('  PowerShell:  $env:LLM_API_KEY = "sk-xxxxxxxx"   # 只有一个 sk-')
        print('               $env:LLM_MODEL   = "deepseek-flash"')
        return 2

    if not args.question:
        parser.print_help()
        print("\n示例：")
        print('  python demo.py "DeepSeek 最近有什么 API 更新？"')
        print('  python demo.py "100 英里等于多少公里？"')
        print("  python demo.py --selftest")
        print("  python demo.py --selftest --live-search")
        return 2

    emit = (lambda _e: None) if args.json else make_printer()
    print("=" * 60)
    print(f"问题：{args.question}")
    try:
        traj = run_agent(
            args.question,
            use_tools=not args.no_tools,
            max_steps=args.max_steps,
            emit=emit,
        )
    except LLMConfigError as e:
        print(f"\n[连接失败] {e}")
        return 3
    if args.json:
        print(json.dumps(traj.to_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
