"""
命令行入口。

  python demo.py --selftest
  python demo.py "Defect Close Rate 的现行口径是什么？"
  python demo.py "Defect Close Rate 的现行口径是什么？" --no-skill
  python demo.py --compare "Defect Close Rate 的现行口径是什么？"
  python demo.py --real "EPA2 PR One Pass Rate 的分子分母是什么？"
"""

from __future__ import annotations

import argparse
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
            hits = ",".join(event.get("skills_hit") or []) or "（未命中）"
            print(f"\n[模式] {event['mode']}    [工具] {tools}")
            print(f"[技能] 索引={'开' if event.get('skill_index') else '关'}  "
                  f"命中={hits}  正文={'已加载' if event.get('skill_body_loaded') else '未加载'}\n")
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


def run_selftest() -> int:
    from doc_tools import SAMPLE_ROOT, read_doc, read_skill_ref, search_doc, set_doc_root
    from registry import dispatch, tool_names
    from skill_registry import index_block, list_skills, load, match

    set_doc_root(SAMPLE_ROOT)
    failed = 0

    def check(name: str, cond: bool, detail: str = "") -> None:
        nonlocal failed
        mark = "PASS" if cond else "FAIL"
        if not cond:
            failed += 1
        extra = f"  {detail}" if detail and not cond else ""
        print(f"  [{mark}] {name}{extra}")

    print(f"文档根目录：{SAMPLE_ROOT}")
    print(f"已注册工具：{', '.join(tool_names())}")

    print("\n== 技能注册 ==")
    skills = list_skills()
    check("扫到 1 个技能", len(skills) == 1, str([s["name"] for s in skills]))
    idx = index_block()
    body = load("qmm_doc_lookup")
    check("索引含技能名", "qmm_doc_lookup" in idx)
    check("正文含步骤与自检", "步骤" in body and "自检" in body)
    check("口径问题会命中", match("Defect Close Rate 的现行口径是什么？") == ["qmm_doc_lookup"])
    check("无关问题不误触发", match("今天天气怎么样") == [])

    print("\n== 文档工具 ==")
    found = search_doc("Defect Close Rate 分母")
    check("能搜到样例 PRD", found["ok"] and "PRD-EPA2-KPI.md" in found["content"], found["content"][:180])
    prd = read_doc("projectAnalysis/EPA2/PRD-EPA2-KPI.md")
    check("能读到现行分母", prd["ok"] and "排除 Internal" in prd["content"])
    comms = read_doc("projectAnalysis/EPA2/PRD-EPA2-KPI-客户沟通版.md")
    check("客户沟通版仍是旧分母", comms["ok"] and "包含 Internal" in comms["content"])
    escaped = read_doc("../README.md")
    check("禁止跳出文档根目录", escaped["ok"] is False)
    missing = read_doc("no_such.md")
    check("缺失文件不抛异常", missing["ok"] is False)
    ref = read_skill_ref("conflict_rules.md")
    check("能读技能引用", ref["ok"] and "客户沟通版" in ref["content"])

    print("\n== dispatch 路由 ==")
    unknown = dispatch("no_such_tool", {})
    check("未知工具返回失败", unknown["ok"] is False)
    bad = dispatch("search_doc", {"query": ""})
    check("空查询被拒绝", bad["ok"] is False)

    print(f"\n结果：{12 - failed} 通过 / {failed} 失败")
    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="QMM 文档口径 skill + harness")
    parser.add_argument("question", nargs="?", help="要问的问题")
    parser.add_argument("--selftest", action="store_true", help="不调模型：技能命中 + 文档工具")
    parser.add_argument("--no-skill", action="store_true", help="对照：不加载技能索引和正文")
    parser.add_argument("--index-only", action="store_true", help="只带技能索引，不加载正文")
    parser.add_argument("--compare", action="store_true", help="同一问题：关 skill / 开 skill 各跑一遍")
    parser.add_argument("--sample", action="store_true", help="强制使用作业包内脱敏样例文档")
    parser.add_argument("--real", action="store_true", help="使用本机 QMM 文档仓（或 QMM_DOC_ROOT）")
    parser.add_argument("--max-steps", type=int, default=8)
    args = parser.parse_args()

    from doc_tools import SAMPLE_ROOT, resolve_default_doc_root, set_doc_root

    if args.selftest:
        return run_selftest()

    if args.sample:
        set_doc_root(SAMPLE_ROOT)
    elif args.real:
        set_doc_root(resolve_default_doc_root(prefer_real=True))
    else:
        set_doc_root(resolve_default_doc_root(prefer_real=True))

    from doc_tools import get_doc_root
    print(f"[文档] {get_doc_root()}")

    if not args.question and not args.compare:
        parser.print_help()
        return 2

    from llm_client import LLMConfigError, get_client
    try:
        get_client()
    except LLMConfigError as e:
        print(f"[配置错误] {e}")
        print('  PowerShell:  $env:LLM_API_KEY = "sk-xxxx"')
        return 2

    from agent import run_agent

    question = args.question or "Defect Close Rate 的现行口径是什么？"
    emit = make_printer()

    try:
        if args.compare:
            print("\n======== 对照 A：关闭技能 ========")
            run_agent(question, use_skills=False, emit=emit, max_steps=args.max_steps)
            print("\n======== 对照 B：加载技能 ========")
            run_agent(question, use_skills=True, load_skill_body=True, emit=emit, max_steps=args.max_steps)
            return 0
        run_agent(
            question,
            use_skills=not args.no_skill,
            load_skill_body=not args.no_skill and not args.index_only,
            emit=emit,
            max_steps=args.max_steps,
        )
        return 0
    except Exception as e:
        name = type(e).__name__
        print(f"\n[运行错误] {name}: {e}")
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
