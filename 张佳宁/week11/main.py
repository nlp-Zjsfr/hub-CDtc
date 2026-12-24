"""
Author: zhangjianing 1026597665@qq.com
Date: 2026-12-24 15:24:16
LastEditors: zhangjianing 1026597665@qq.com
LastEditTime: 2026-12-24 15:28:09
FilePath: /hub-CDtc/张佳宁/week11/main.py
Description: 这是默认设置,请设置`customMade`, 打开koroFileHeader查看配置 进行设置: https://github.com/OBKoro1/koro1FileHeader/wiki/%E9%85%8D%E7%BD%AE
"""

"""Week 11 入口：指定本地复习路径 → 清洗分块提炼大纲 → 运行 Skill-Aware Harness 生成回复。"""

import argparse
import sys

from config import NOTES_DIR
from harness.skill_loader import discover_skills
from pipeline.ingestor import ingest_path


def main() -> int:
    ap = argparse.ArgumentParser(description="个人复习知识 RAG + Skill Harness")
    ap.add_argument(
        "question", nargs="?", default="", help="可选：单次提问；留空则进入多轮交互模式"
    )
    ap.add_argument(
        "--path",
        default="/Users/huifeidexitieshi/Documents/Agent_study/学习文档汇总",
        help="指定本地复习文档文件夹或单文件路径（会先执行清洗、分块与大纲提炼）",
    )
    ap.add_argument("--skill", default="", help="可选：显式指定优先使用哪个 Skill 名称")
    ap.add_argument(
        "--list-skills",
        action="store_true",
        help="列出当前 skills/ 目录下已发现的所有 Skill",
    )
    ap.add_argument(
        "--no-skills", action="store_true", help="对照组模式：禁用 Skill 加载"
    )
    ap.add_argument("--max-steps", type=int, default=8, help="单轮最大工具步数，默认 8")
    args = ap.parse_args()

    if args.list_skills:
        skills = discover_skills()
        print(f"已发现 {len(skills)} 个 Skill：")
        for name, info in skills.items():
            print(f"  - {name}: {info['description']} ({info['path']})")
        return 0

    if args.path:
        ingest_path(args.path)

    from harness.runner import StudySkillHarness

    try:
        harness = StudySkillHarness(
            max_steps=args.max_steps, enable_skills=not args.no_skills
        )
    except ValueError as e:
        print(f"[配置错误] {e}")
        return 2

    def _wrap_q(q: str) -> str:
        if args.skill and not args.no_skills:
            return f"请使用 `{args.skill}` 这个 Skill 来完成以下任务：{q}"
        return q

    if args.question:
        ans, trace = harness.run(_wrap_q(args.question))
        print(f"\n[调用链] {[t['tool'] for t in trace]}\n")
        print(ans)
        return 0

    history: list[dict] = []
    print(f"个人复习 RAG + Skill Harness 已启动（默认笔记目录：{NOTES_DIR}）")
    print(
        "提示：可直接输入问题，或输入 `/path 你的本地路径` 动态切换复习资料，输入 exit 退出。\n"
    )
    while True:
        try:
            q = input("你：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            break
        if not q:
            continue
        if q.lower() in ("exit", "quit"):
            break
        if q.startswith("/path "):
            target = q[6:].strip()
            try:
                ingest_path(target)
            except Exception as e:
                print(f"[入库失败] {e}")
            continue

        ans, trace = harness.run(_wrap_q(q), history=history)
        print(f"\n[调用链] {[t['tool'] for t in trace]}")
        print(f"\n助手：\n{ans}\n" + "-" * 50)
        history.extend(
            [{"role": "user", "content": q}, {"role": "assistant", "content": ans}]
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
