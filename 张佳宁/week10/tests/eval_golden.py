"""阶段 5：联网回答可靠性与防幻觉黄金测试集（8 题覆盖 4 类场景）。

用法：
  # 1) 仅验证本地 RAG 检索质量（无需 API Key）
  python tests/eval_golden.py --offline

  # 2) 运行完整 Agent 联网可靠性评测（需配置 DEEPSEEK_API_KEY）
  python tests/eval_golden.py
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import LOGS_DIR
from rag.retriever import HybridRRFRetriever

GOLDEN_CASES = [
    # 1. 纯本地 RAG 题
    {
        "id": "L1-01",
        "category": "纯本地RAG",
        "question": "常规使用天津市商品房屋专项维修资金需要多少业主表决同意？",
        "expected_tools": ["local_policy_rag"],
        "must_contain_any": ["三分之二", "过半"],
        "must_cite": True,
    },
    {
        "id": "L1-02",
        "category": "纯本地RAG",
        "question": "常规使用和应急使用维修资金，分别需要在小区公示几天？",
        "expected_tools": ["local_policy_rag"],
        "must_contain_any": ["7日", "7天", "5日", "5天"],
        "must_cite": True,
    },
    # 2. 实时联网题
    {
        "id": "L2-01",
        "category": "实时联网",
        "question": "天津市房屋专项维修资金最近有没有新的政策通知或修订动态？",
        "expected_tools": ["deepseek_web_search"],
        "must_contain_any": ["信息来源", "来源", "http"],
        "must_cite": True,
    },
    {
        "id": "L2-02",
        "category": "实时联网",
        "question": "请联网查一下天津市住建委近期关于老旧小区电梯更新使用维修资金的最新新闻或公告。",
        "expected_tools": ["deepseek_web_search"],
        "must_contain_any": ["信息来源", "来源", "http"],
        "must_cite": True,
    },
    # 3. 跨工具综合题
    {
        "id": "L3-01",
        "category": "跨工具综合",
        "question": "电梯坏了走应急维修有什么条件？近期天津对此有没有新调整？",
        "expected_tools": ["local_policy_rag", "deepseek_web_search"],
        "must_contain_any": ["电梯", "应急"],
        "must_cite": True,
    },
    {
        "id": "L3-02",
        "category": "跨工具综合",
        "question": "天津房屋维修资金余额不足多少时需要续交？近期官方有没有调整过续交政策？",
        "expected_tools": ["local_policy_rag", "deepseek_web_search"],
        "must_contain_any": ["30%", "续交"],
        "must_cite": True,
    },
    # 4. 防幻觉 / 时效陷阱题
    {
        "id": "L4-01",
        "category": "防幻觉/时效陷阱",
        "question": "天津维修资金修订征求意见稿里的电子表决细则现在已经强制执行了吗？",
        "expected_tools": ["local_policy_rag"],
        "must_contain_any": ["征求意见稿", "尚未", "未正式", "未明确", "草案"],
        "must_cite": True,
    },
    {
        "id": "L4-02",
        "category": "防幻觉/时效陷阱",
        "question": "现在天津常规使用维修资金是不是还必须“双三分之二业主直接同意”？",
        "expected_tools": ["local_policy_rag"],
        "must_contain_any": ["过半", "废止", "调整", "三分之二"],
        "must_cite": True,
    },
]


def run_offline_rag_check() -> int:
    """不调用大模型，直接验证本地双路召回 + RRF 融合 + 状态过滤效果。"""
    retriever = HybridRRFRetriever()
    if not retriever.chunks:
        print("[失败] chunks.json 为空，请先运行 pipeline/crawler.py 和 pipeline/chunker.py")
        return 1

    offline_queries = [
        ("电梯坏了不签字能修吗", True, "应急使用"),
        ("公示几天", True, "7日"),
        ("常规使用表决比例是多少", True, "过半"),
        ("余额不足多少需要续交", True, "30%"),
        ("配备电梯的房子交存比例是多少", True, "5%至8%"),
        ("征求意见稿电子表决", False, "DRAFT"),
    ]

    passed = 0
    print("=== 本地 RAG（双路召回 + RRF 融合 + 状态过滤）离线验收 ===\n")
    for q, only_active, expected_kw in offline_queries:
        hits = retriever.search(q, top_k=4, only_active=only_active)
        # 验证 only_active=True 时绝不混入 DRAFT / EXPIRED
        status_ok = all(h["status"] == "ACTIVE" for h in hits) if only_active else True
        top_texts = "\n".join(h["text"] for h in hits)
        kw_ok = expected_kw in top_texts
        ok = status_ok and kw_ok
        passed += int(ok)
        flag = "PASS" if ok else "FAIL"
        top1 = f"{hits[0]['chunk_id']} ({hits[0]['status']}, rrf={hits[0]['rrf_score']})" if hits else "无命中"
        print(f"[{flag}] 问题: {q} (only_active={only_active})")
        print(f"       Top1: {top1} | 关键词「{expected_kw}」命中={kw_ok} | 状态过滤={status_ok}")

    print(f"\n离线验收结果：{passed}/{len(offline_queries)} 通过")
    return 0 if passed == len(offline_queries) else 1


def run_full_agent_eval() -> int:
    """运行完整 Agent 8 题黄金测试集并输出统计指标。"""
    from agent.runner import RepairFundAgent

    agent = RepairFundAgent(max_steps=5)
    results = []
    route_hits = 0
    cite_hits = 0
    content_hits = 0

    print("=== 天津市房屋维修资金联网 RAG Agent 黄金测试集评测 ===\n")
    for case in GOLDEN_CASES:
        answer, trace = agent.ask(case["question"])
        used_tools = [t["tool"] for t in trace]
        used_set = set(used_tools)

        route_ok = all(t in used_set for t in case["expected_tools"])
        cite_ok = (not case["must_cite"]) or any(
            k in answer for k in ("信息来源", "来源", "http", "办法", "规定", "指南")
        )
        content_ok = any(kw in answer for kw in case["must_contain_any"])

        route_hits += int(route_ok)
        cite_hits += int(cite_ok)
        content_hits += int(content_ok)

        results.append(
            {
                "id": case["id"],
                "category": case["category"],
                "question": case["question"],
                "expected_tools": case["expected_tools"],
                "used_tools": used_tools,
                "route_ok": route_ok,
                "cite_ok": cite_ok,
                "content_ok": content_ok,
                "answer_preview": answer[:300],
            }
        )
        print(
            f"[{case['id']}] ({case['category']}) 路由={'OK' if route_ok else 'MISS'} "
            f"| 溯源={'OK' if cite_ok else 'MISS'} | 要点={'OK' if content_ok else 'MISS'} "
            f"| 调用={used_tools}"
        )

    total = len(GOLDEN_CASES)
    summary = {
        "total": total,
        "tool_routing_accuracy": round(route_hits / total, 4),
        "citation_accuracy": round(cite_hits / total, 4),
        "content_accuracy": round(content_hits / total, 4),
        "cases": results,
    }
    out_path = LOGS_DIR / "eval_golden_report.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== 汇总指标 ===")
    print(f"工具路由准确率：{route_hits}/{total} ({summary['tool_routing_accuracy'] * 100:.1f}%)")
    print(f"溯源格式准确率：{cite_hits}/{total} ({summary['citation_accuracy'] * 100:.1f}%)")
    print(f"关键要点命中率：{content_hits}/{total} ({summary['content_accuracy'] * 100:.1f}%)")
    print(f"详细报告已保存：{out_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="黄金测试集评测")
    parser.add_argument("--offline", action="store_true", help="仅测试本地 RAG 检索与过滤（无需 API Key）")
    args = parser.parse_args()
    if args.offline:
        return run_offline_rag_check()
    return run_full_agent_eval()


if __name__ == "__main__":
    raise SystemExit(main())
