"""命令行入口。

  python main.py --probe
  python main.py "BlackScholesPricer 的 priceValue 里 spot 从哪来？"
  python main.py "…" --mode cli
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from common.llm_client import describe_config
from tools import registry


PROBE = [
    ("joern_dataflow", {
        "class_name": "BlackScholesPricer",
        "method_name": "priceValue",
        "variable": "spot",
    }),
    ("extract_code_entities", {
        "text": "In the attached lineage appendix, value_at_risk is dependent on delta_exposure in market_risk scope; see procedure measure.",
    }),
    ("extract_code_entities", {"class_name": "MarketData"}),
    ("semantic_embed", {
        "text": "Black-Scholes European option price from spot and strike",
        "top_k": 3,
    }),
    ("verify_dependency", {
        "left": "delta-normal VaR uses z * volatility * abs(delta * spot)",
        "right": "ParametricVarCalculator.measure assigns valueAtRisk from exposure and volatility",
    }),
    ("joern_dataflow", {"class_name": ""}),
    ("joern_dataflow", {"class_name": "NoSuchRiskClass"}),
]


def probe() -> int:
    failed = 0
    for name, args in PROBE:
        res = registry.dispatch(name, args)
        ok = "OK" if res["ok"] else f"FAIL:{res['error_type']}"
        print(f"\n==== {ok} {name} {args} · {res['latency_ms']} ms")
        print(res["content"])
        if name == "joern_dataflow" and args.get("class_name") == "BlackScholesPricer":
            if "local-def-use" not in res["content"] and "引擎 joern" not in res["content"]:
                failed += 1
                print("!! 数据流结果没有标明引擎")
            if "market.spot" not in res["content"]:
                failed += 1
                print("!! 没有看到 market.spot")
        if name == "joern_dataflow" and args.get("class_name") == "":
            if res["ok"] or res["error_type"] != "exec_error":
                failed += 1
                print("!! 空 class 应该是参数错误")
        if name == "joern_dataflow" and args.get("class_name") == "NoSuchRiskClass":
            if res["error_type"] != "empty":
                failed += 1
                print("!! 不存在的 class 应该是 empty")
    cfg = describe_config()
    print("\n==== 模型接口")
    print(cfg["blocked"] if not cfg["configured"] else f"已配置 {cfg['via']} · {cfg['model']}")
    return failed


def main() -> int:
    parser = argparse.ArgumentParser(description="Data Lineage Finder")
    parser.add_argument("question", nargs="?")
    parser.add_argument("--mode", default="function_call", choices=["function_call", "cli", "no_tools"])
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--probe", action="store_true", help="直接跑四个工具，不调用对话模型")
    args = parser.parse_args()
    if args.probe or not args.question:
        if not args.question:
            return probe() if args.probe else _help(parser)
        return probe()

    if args.mode == "cli":
        from modes.cli.runner import run
    elif args.mode == "no_tools":
        from harness.react import NoToolProvider, run_agent

        async def run(question, emit=None, max_steps=8):
            return await run_agent(question, NoToolProvider(), max_steps=max_steps, emit=emit)
    else:
        from modes.function_call.runner import run

    traj = asyncio.run(run(args.question, max_steps=args.max_steps))
    for step in traj.steps:
        mark = "OK" if step.ok else step.error_type
        print(f"\n[{step.step}] {mark} {step.tool} {step.args}")
        print(step.observation)
    print("\n---- 回答 ----")
    print(traj.final_answer)
    return 0


def _help(parser: argparse.ArgumentParser) -> int:
    parser.print_help()
    print("\n先看工具本身：python main.py --probe")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
