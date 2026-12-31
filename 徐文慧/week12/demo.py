"""命令行入口：跑一遍「父代理 + 子代理」harness，逐事件打印。

用法（在 homework_subagent/ 目录下）：
  python demo.py --selftest                      # 不花 Key：离线脚本模型跑全套断言
  python demo.py                                 # 离线跑默认题
  python demo.py "对比太极股份与海康威视 2024 年的营业收入与研发投入占营业收入比例"
  python demo.py --live "..."                    # 真模型（要 LLM_API_KEY），子代理也用真模型
  python demo.py --depth 0 "..."                 # 对照：不许派子代理
  python demo.py --concurrent 1 "..."            # 同时只允许 1 个子代理
  python demo.py --isolation subprocess "..."    # 子代理跑在独立进程
  python demo.py --json "..."                    # 打印整份记录（也写到 outputs/logs/subagent_run.json）
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

DEFAULT_QUESTION = "对比太极股份与海康威视 2024 年的营业收入与研发投入占营业收入比例，各公司各派一个子代理去查。"


def make_printer() -> callable:
    started = time.perf_counter()

    def emit(event: dict) -> None:
        et = event.get("type")
        if et == "start":
            policy = event.get("policy", {})
            print(f"\n[模式] {event['mode']}   [主代理工具] {', '.join(event['tools'])}")
            print(f"[笼子] max_depth={policy.get('max_depth')} max_concurrent={policy.get('max_concurrent')} "
                  f"sub_max_steps={policy.get('sub_max_steps')} isolation={policy.get('isolation')}")
        elif et == "spawn":
            print(f"  ⇒ 派发 {event['id']}  角色={event['role']} 上下文={event.get('context_mode')} "
                  f"产出={event.get('output_format')} 工具={event.get('tools')} "
                  f"深度={event.get('depth')} 隔离={event.get('isolation')}")
        elif et == "tool_start":
            print(f"  → 第 {event['step']} 步  {event['tool']}  {_short(event.get('args'))}")
        elif et == "tool_end":
            flag = "OK " if event.get("ok") else "ERR"
            print(f"    [{flag}] {(event.get('observation') or '').replace(chr(10), ' | ')[:200]}")
        elif et == "sub_tool":
            print(f"      · 子代理 {event['id']} 第 {event['step']} 步  {event['tool']}  {_short(event.get('args'))}")
        elif et == "subagent_done":
            print(f"  ⇐ 子代理 {event['id']} {event['status']}（{event.get('steps')} 步）")
        elif et == "notification":
            print(f"  ✉ 完成通知送达父代理（新的一轮）：{event['id']} {event['status']}")
        elif et == "final":
            r = event["result"]
            print(f"\n[答案]\n{r['final_answer']}")
            print(f"\n[统计] 主代理 {len(r['steps'])} 步 / 子代理 {len(r['subagents'])} 个 / "
                  f"完成通知 {r['notifications']} 次 / {r['total_ms']}ms")
            print(f"[墙钟] {int((time.perf_counter() - started) * 1000)}ms")

    return emit


def _short(obj) -> str:
    s = json.dumps(obj, ensure_ascii=False) if not isinstance(obj, str) else obj
    return s if len(s) <= 160 else s[:160] + "…"


def run_cli(args) -> int:
    from agent import Policy, run_agent
    from llm_client import LLMConfigError, get_client

    if args.live:
        try:
            get_client()
        except LLMConfigError as e:
            print(f"[配置错误] {e}")
            print('  PowerShell:  $env:LLM_API_KEY = "sk-xxxx"')
            return 2
        llm = None   # run_agent 里用真模型 chat
        mode = "live"
    else:
        from llm_client import make_offline_llm
        llm = make_offline_llm()
        mode = "offline"

    policy = Policy(
        max_depth=args.depth,
        max_concurrent=args.concurrent,
        max_steps=args.max_steps,
        sub_max_steps=args.sub_max_steps,
        sub_timeout_s=args.sub_timeout,
        isolation=args.isolation,
        enable_delegation=not args.no_delegation,
    )
    question = args.question or DEFAULT_QUESTION
    emit = None if args.quiet else make_printer()
    try:
        result = run_agent(question, llm=llm, policy=policy, emit=emit, mode=mode)
    except Exception as e:
        print(f"\n[运行错误] {type(e).__name__}: {e}")
        return 3

    if args.json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=1))
    elif args.quiet:
        print(result.final_answer)

    from paths import LOGS
    path = LOGS / "subagent_run.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"question": question, "mode": mode,
              "policy": {"max_depth": policy.max_depth, "max_concurrent": policy.max_concurrent,
                         "max_steps": policy.max_steps, "sub_max_steps": policy.sub_max_steps,
                         "sub_timeout_s": policy.sub_timeout_s, "isolation": policy.isolation,
                         "enable_delegation": policy.enable_delegation},
              "result": result.to_dict()}
    path.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n记录已写入 outputs/logs/subagent_run.json")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="第 12 周作业：在 harness 中派发子代理")
    parser.add_argument("question", nargs="?", help="要问的问题")
    parser.add_argument("--selftest", action="store_true", help="不调模型：跑离线全套断言")
    parser.add_argument("--live", action="store_true", help="用真模型（需 LLM_API_KEY）")
    parser.add_argument("--json", action="store_true", help="输出整份 JSON 记录")
    parser.add_argument("--quiet", action="store_true", help="只打印最终答案")
    parser.add_argument("--depth", type=int, default=1, help="max_depth（0 禁止派 / 1 一层 / 2 可再派一层）")
    parser.add_argument("--concurrent", type=int, default=4, help="max_concurrent")
    parser.add_argument("--max-steps", type=int, default=10, help="主代理步数上限")
    parser.add_argument("--sub-max-steps", type=int, default=4, help="子代理步数上限")
    parser.add_argument("--sub-timeout", type=float, default=60.0, help="子代理墙钟超时（秒）")
    parser.add_argument("--isolation", choices=["thread", "subprocess"], default="thread")
    parser.add_argument("--no-delegation", action="store_true", help="关掉派发能力（单代理对照）")
    args = parser.parse_args()

    if args.selftest:
        from selftest import run_selftest
        return run_selftest()
    return run_cli(args)


if __name__ == "__main__":
    raise SystemExit(main())