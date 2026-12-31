"""
多国 AI 新闻调研（派生 Subagent + 主 Agent 汇总对比）CLI 入口。

默认行为：
  - 默认所有 Agent（主 Agent + 12 个派生国家 Subagent）均调用 DeepSeek API（live=True）；
  - 12 个目标国家：中国、美国、俄罗斯、日本、英国、法国、奥地利、肯尼亚、印度、土耳其、印度尼西亚、阿联酋；
  - 4 个核心焦点：AI安全、AI国防应用、AI民生就业、AI建设；
  - 如需无 API Key 快速体验/回归测试，可加 `--offline`。

使用方式（在 week12 目录）：
  $env:DEEPSEEK_API_KEY = "sk-xxx"
  python multi_agent/run_team.py                                  # 默认：DeepSeek API + 全部 12 国
  python multi_agent/run_team.py --countries 中国,美国,阿联酋      # 指定部分国家
  python multi_agent/run_team.py --question "重点对比美、英、法、奥在AI安全监管上的差异"
  python multi_agent/run_team.py --offline                        # 离线规则汇总模式（仍抓真实新闻，不调 DeepSeek）
  python multi_agent/run_team.py --json                           # 输出完整 JSON
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common import llm_client  # noqa: E402
from common.countries import ALL_COUNTRY_NAMES, DIMENSION_LABELS  # noqa: E402
from common.paths import LOGS, REPORTS  # noqa: E402

DEFAULT_QUESTION = (
    "调研并横向对比中国、美国、俄罗斯、日本、英国、法国、奥地利、肯尼亚、印度、土耳其、印度尼西亚、阿联酋"
    "12个国家最新的 AI 相关新闻，重点关注 AI安全、AI在国防上的应用、AI对民生就业的影响、AI建设四个维度，"
    "给出跨国对比结论并标注媒体出处。"
)

SAMPLE_QUESTIONS = [
    {
        "label": "12国全维度全景对比（默认）",
        "expect": "answer",
        "countries": list(ALL_COUNTRY_NAMES),
        "question": DEFAULT_QUESTION,
    },
    {
        "label": "中美欧（英法奥）AI安全与建设",
        "expect": "answer",
        "countries": ["中国", "美国", "英国", "法国", "奥地利"],
        "question": "重点对比中国、美国、英国、法国、奥地利在 AI安全治理与 AI算力基础设施建设上的最新进展与路径差异。",
    },
    {
        "label": "国防AI对比：美俄中土英法",
        "expect": "answer",
        "countries": ["美国", "俄罗斯", "中国", "土耳其", "英国", "法国"],
        "question": "聚焦 AI在国防上的应用，对比美国、俄罗斯、中国、土耳其、英国、法国的最新军事AI动向与安全约束。",
    },
    {
        "label": "新兴与中东：印/印尼/肯/阿联酋",
        "expect": "answer",
        "countries": ["印度", "印度尼西亚", "肯尼亚", "阿联酋"],
        "question": "对比印度、印度尼西亚、肯尼亚、阿联酋在 AI对民生就业的影响 与 AI算力/数据中心建设方面的最新动态。",
    },
    {
        "label": "东亚对比：中国与日本",
        "expect": "answer",
        "countries": ["中国", "日本"],
        "question": "对比中国与日本在 AI安全、国防应用、民生就业与 AI基础设施建设四个维度的最新新闻。",
    },
    {
        "label": "应拒答：超范围国家（德国/巴西）",
        "expect": "refuse",
        "countries": [],
        "question": "请对比德国与巴西最新的 AI 国防应用与就业影响。",
    },
]


def _jsonable(value):
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _summarize_tokens(token_usage: list[dict]) -> dict:
    prompt = sum(int(u.get("prompt") or 0) for u in token_usage)
    completion = sum(int(u.get("completion") or 0) for u in token_usage)
    return {
        "calls": len(token_usage),
        "prompt": prompt,
        "completion": completion,
        "total": prompt + completion,
        "by_agent": token_usage,
    }


def run_team(
    *,
    live: bool = True,
    question: str = DEFAULT_QUESTION,
    countries: list[str] | None = None,
    top_k: int = 4,
    max_concurrency: int = 6,
) -> dict:
    """
    运行一轮多国 AI 新闻调研图。
    默认 live=True：所有 Agent（主 Agent 与 12 个派生国家 Subagent）均调用 DeepSeek API。
    """
    # 在真模型模式下提前校验 DeepSeek Key，避免 12 个 Subagent 并发时报出 12 次缺 Key
    if live:
        llm_client.get_client()

    # 懒加载 langgraph，避免 /api/samples 等轻量接口被 import 拖慢
    from multi_agent.graph import GRAPH_SPEC, build_graph

    t0 = time.perf_counter()
    question = (question or "").strip() or DEFAULT_QUESTION
    requested = [c.strip() for c in (countries or []) if c and c.strip()]

    graph = build_graph()
    thread_id = f"ai-news-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    config = {
        "configurable": {"thread_id": thread_id},
        "max_concurrency": max(1, min(12, int(max_concurrency or 6))),
    }
    inputs = {
        "question": question,
        "requested_countries": requested,
        "live": bool(live),
        "top_k": max(1, min(8, int(top_k or 4))),
        "scope": {},
        "subagent_tasks": [],
        "subagent_reports": [],
        "draft": "",
        "review": {},
        "loop_count": 0,
        "token_usage": [],
        "log": [],
    }

    updates = []
    for chunk in graph.stream(inputs, config=config, stream_mode="updates"):
        for node, delta in chunk.items():
            country_tag = None
            if node == "country_subagent" and isinstance(delta, dict):
                reps = delta.get("subagent_reports") or []
                if reps:
                    country_tag = reps[0].get("country")
            updates.append({
                "node": node,
                "country": country_tag,
                "delta": _jsonable(delta),
                "state": _jsonable(graph.get_state(config).values),
            })

    final = _jsonable(graph.get_state(config).values)
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    usage_summary = _summarize_tokens(final.get("token_usage") or [])

    record = {
        "question": question,
        "mode": "live" if live else "offline",
        "llm": llm_client.describe_config(),
        "elapsed_ms": elapsed_ms,
        "usage": usage_summary,
        "graph": GRAPH_SPEC,
        "updates": updates,
        "final": final,
    }

    LOGS.mkdir(parents=True, exist_ok=True)
    (LOGS / "team_run.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )

    if final.get("draft"):
        REPORTS.mkdir(parents=True, exist_ok=True)
        (REPORTS / "latest_report.md").write_text(final["draft"], encoding="utf-8")

    return record


def print_record(record: dict) -> None:
    llm_info = record.get("llm") or {}
    print(f"问题：{record['question']}")
    print(
        f"模式：{record['mode']}（默认 DeepSeek API：{llm_info.get('model')} @ {llm_info.get('base_url')}）"
    )
    print(f"总耗时：{record['elapsed_ms'] / 1000:.2f} s\n")

    for i, u in enumerate(record["updates"], 1):
        tag = f"{u['node']}:{u['country']}" if u.get("country") else u["node"]
        print(f"第 {i:02d} 步  [{tag}]")
        for line in u["delta"].get("log", []):
            print(f"    {line}")

    final = record["final"]
    usage = record.get("usage") or {}
    verdict = "通过" if final["review"].get("passed") else "未通过"
    print(
        f"\n退回次数：{final['loop_count']}  审查：{verdict}  "
        f"DeepSeek 调用：{usage.get('calls', 0)} 次（Token 总计 {usage.get('total', 0)}）"
    )
    if final["review"].get("issues"):
        print("审查问题：")
        for iss in final["review"]["issues"]:
            print(f"  - {iss}")

    print("\n================ 主 Agent 最终汇总与跨国对比报告 ================\n")
    print(final["draft"])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="多国 AI 新闻调研多智能体（派生隔离 Subagent + 主 Agent 汇总对比，默认 DeepSeek API）"
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="使用离线确定性汇总模式（不调用 DeepSeek API；默认调用 DeepSeek API）",
    )
    parser.add_argument("--question", default=DEFAULT_QUESTION, help="自定义调研问题")
    parser.add_argument(
        "--countries",
        default="",
        help="可选：逗号分隔的国家子集（如 中国,美国,阿联酋）；留空按问题或默认全部 12 国",
    )
    parser.add_argument("--top-k", type=int, default=4, help="每个国家每个维度检索新闻条数（1-8，默认 4）")
    parser.add_argument("--concurrency", type=int, default=6, help="Subagent 最大并行数（1-12，默认 6）")
    parser.add_argument("--json", action="store_true", help="输出完整 JSON")
    args = parser.parse_args()

    countries = [c.strip() for c in args.countries.replace("，", ",").split(",") if c.strip()] if args.countries else []
    record = run_team(
        live=not args.offline,
        question=args.question,
        countries=countries,
        top_k=args.top_k,
        max_concurrency=args.concurrency,
    )
    if args.json:
        print(json.dumps(record, ensure_ascii=False))
    else:
        print_record(record)
        print("\n运行轨迹已写入 outputs/logs/team_run.json")
        print("最新报告已写入 outputs/reports/latest_report.md")


if __name__ == "__main__":
    main()
