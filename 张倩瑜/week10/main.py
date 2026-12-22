"""命令行。

  python main.py --probe
  python main.py "表外项目的信用转换系数在哪一章？"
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
    ("search_regulation", {"query": "off-balance sheet credit conversion factors", "top_k": 2}),
    ("search_regulation", {"query": "表外项目的信用转换系数", "top_k": 2}),
    ("search_regulation", {"query": "expected shortfall 97.5", "family": "market_ima", "top_k": 1}),
    ("query_graph", {"op": "components", "node": "FRTB SA"}),
    ("query_graph", {"op": "components", "node": "CRE32", "rel": "CALCULATES"}),
    ("query_graph", {"op": "chain", "start": "OSFI chapter 5", "goal": "CRE32"}),
    ("query_graph", {"op": "timeline", "node": "CRE32", "as_of": "2026-12-18"}),
    ("query_graph", {"op": "exists", "src": "CRE20", "dst": "PD", "rel": "REQUIRES"}),
    ("query_graph", {"op": "exists", "src": "CRE50", "dst": "off-balance sheet", "rel": "CONVERTS"}),
    ("query_graph", {"op": "exists", "src": "IMA default risk", "dst": "VaR", "rel": "USES"}),
    ("query_graph", {"op": "exists", "src": "expected shortfall", "dst": "VaR", "rel": "REPLACES"}),
    ("search_regulation", {"query": ""}),
]


def probe() -> int:
    failed = 0
    for name, args in PROBE:
        res = registry.dispatch(name, args)
        mark = "OK" if res["ok"] else f"FAIL:{res['error_type']}"
        print(f"\n==== {mark} {name} {args} · {res['latency_ms']} ms")
        print(res["content"][:900])
        if name == "search_regulation" and args.get("query") == "":
            if res["ok"] or res["error_type"] != "exec_error":
                failed += 1
                print("!! 空 query 应该是参数错误")
        if args.get("op") == "exists" and args.get("rel") == "REQUIRES":
            if "没有这条边" not in res["content"]:
                failed += 1
                print("!! CRE20 到 PD 的 REQUIRES 应该明确没有")
        if args.get("op") == "components" and args.get("node") == "FRTB SA":
            for piece in ("SBM", "DRC_SA", "RRAO"):
                if piece not in res["content"]:
                    failed += 1
                    print("!! 缺组件", piece)
    cfg = describe_config()
    print("\n==== 模型接口")
    print(cfg["blocked"] if not cfg["configured"] else f"已配置 {cfg['via']} · {cfg['model']}")
    return failed


def main() -> int:
    parser = argparse.ArgumentParser(description="Credit / market risk regulation agent")
    parser.add_argument("question", nargs="?")
    parser.add_argument("--max-steps", type=int, default=6)
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    if args.probe or not args.question:
        if args.question:
            return probe()
        if args.probe:
            return probe()
        parser.print_help()
        print("\n先看工具：python main.py --probe")
        return 2
    from modes.function_call.runner import run
    traj = asyncio.run(run(args.question, max_steps=args.max_steps))
    for step in traj.steps:
        mark = "OK" if step.ok else step.error_type
        print(f"\n[{step.step}] {mark} {step.tool} {step.args}")
        print(step.observation[:1200])
    print("\n---- 回答 ----")
    print(traj.final_answer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
