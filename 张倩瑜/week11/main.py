"""命令行入口。

  python main.py --probe
  python main.py --assemble "变量 spot 从哪来？"
  python main.py "BlackScholesPricer 的 priceValue 里 spot 从哪来？"
  python main.py --harness
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from common.llm_client import LLMConfigError, describe_config
from common.paths import OUTPUTS
from harness.react import build_system
from skills import registry as skill_registry
from tools import registry

HARNESS_QUESTIONS = [
    "BlackScholesPricer 的 priceValue 里，变量 spot 从哪来？",
    "贷款 EAD 和 Black-Scholes 期权价格是不是同一个业务对象？先做语义召回，再用判定工具。不要因为词表里有 EAD 就说源码里有这个 class。",
    "VaR 和 Expected Shortfall 在市场风险监管里分别对应哪条计量要求？",
]

PROBE = [
    ("joern_dataflow", {
        "class_name": "BlackScholesPricer",
        "method_name": "priceValue",
        "variable": "spot",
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
    ("query_graph", {"op": "components", "node": "FRTB SA"}),
    ("search_regulation", {"query": "expected shortfall 97.5", "family": "market_ima", "top_k": 2}),
    ("joern_dataflow", {"class_name": ""}),
]


def probe() -> int:
    failed = 0
    print("==== 技能索引")
    print(skill_registry.index_block())
    for name, args in PROBE:
        res = registry.dispatch(name, args)
        ok = "OK" if res["ok"] else f"FAIL:{res['error_type']}"
        print(f"\n==== {ok} {name} {args} · {res['latency_ms']} ms")
        print((res.get("content") or "")[:900])
        if name == "joern_dataflow" and args.get("class_name") == "BlackScholesPricer":
            if "market.spot" not in res["content"]:
                failed += 1
                print("!! 没有看到 market.spot")
        if name == "joern_dataflow" and args.get("class_name") == "":
            if res["ok"] or res["error_type"] != "exec_error":
                failed += 1
                print("!! 空 class 应该是参数错误")
        if args.get("op") == "components" and args.get("node") == "FRTB SA":
            for piece in ("SBM", "DRC_SA", "RRAO"):
                if piece not in res["content"]:
                    failed += 1
                    print("!! 缺组件", piece)
    cfg = describe_config()
    print("\n==== 模型接口")
    print(cfg["blocked"] if not cfg["configured"] else f"已配置 {cfg['via']} · {cfg['model']}")
    return failed


def assemble(question: str, max_steps: int) -> int:
    block, hits = skill_registry.assemble_block(question)
    today = datetime.now().strftime("%Y-%m-%d")
    system = build_system(max_steps, today, block)
    print(f"[技能命中] {hits or '无'}")
    print(f"[注入正文] {'是' if hits else '否'}")
    print(f"[system 字符] {len(system)}")
    print("---- system ----")
    print(system)
    return 0


def _print_traj(traj) -> None:
    print(f"[技能] hit={traj.skills_hit} injected={traj.skills_injected}")
    for step in traj.steps:
        mark = "OK" if step.ok else step.error_type
        print(f"\n[{step.step}] {mark} {step.tool} {step.args}")
        print(step.observation)
    print("\n---- 回答 ----")
    print(traj.final_answer)


def _save_traj(traj, stem: str) -> Path:
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    path = OUTPUTS / f"{stem}.json"
    path.write_text(json.dumps(traj.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return path


async def _run_one(question: str, max_steps: int):
    from modes.function_call.runner import run
    return await run(question, max_steps=max_steps)


def run_question(question: str, max_steps: int, stem: str | None = None) -> int:
    try:
        traj = asyncio.run(_run_one(question, max_steps))
    except LLMConfigError as e:
        print(e)
        return 2
    _print_traj(traj)
    if stem:
        path = _save_traj(traj, stem)
        print(f"\n[轨迹] {path}")
    return 0


def run_harness(max_steps: int) -> int:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary = []
    for i, question in enumerate(HARNESS_QUESTIONS, start=1):
        print(f"\n======== 题 {i} ========")
        print(question)
        block, hits = skill_registry.assemble_block(question)
        print(f"[技能命中] {hits or '无'}  注入块 {len(block)} 字")
        try:
            traj = asyncio.run(_run_one(question, max_steps))
        except LLMConfigError as e:
            print(e)
            return 2
        _print_traj(traj)
        path = _save_traj(traj, f"harness_{stamp}_q{i}")
        print(f"[轨迹] {path}")
        summary.append({
            "question": question,
            "skills_hit": traj.skills_hit,
            "skills_injected": traj.skills_injected,
            "step_count": traj.step_count,
            "tools": [s.tool for s in traj.steps],
            "final_answer": traj.final_answer,
            "trace": str(path),
        })
    out = OUTPUTS / f"harness_{stamp}_summary.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[汇总] {out}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Credit / market risk lineage skill harness")
    parser.add_argument("question", nargs="?")
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--probe", action="store_true", help="直接跑工具与技能索引，不调用对话模型")
    parser.add_argument("--assemble", action="store_true", help="只组装 system 与技能块，不调用对话模型")
    parser.add_argument("--harness", action="store_true", help="跑三道血缘题并落盘轨迹")
    args = parser.parse_args()

    if args.probe:
        return probe()
    if args.harness:
        return run_harness(args.max_steps)
    if args.assemble:
        if not args.question:
            parser.print_help()
            return 2
        return assemble(args.question, args.max_steps)
    if not args.question:
        parser.print_help()
        print("\n先看技能与工具：python main.py --probe")
        return 2
    return run_question(args.question, args.max_steps)


if __name__ == "__main__":
    raise SystemExit(main())
