"""Week 12 入口：个人复习知识 RAG + Skill 渐进式加载 + Subagent 委派协作 Harness。"""

import argparse

from config import NOTES_DIR
from harness.skill_loader import discover_skills
from harness.subagents import list_subagents
from pipeline.ingestor import ingest_path


def main() -> int:
    ap = argparse.ArgumentParser(description="Week 12 · 个人复习 RAG + Skill + Subagent Harness")
    ap.add_argument("question", nargs="?", default="", help="可选：单次提问；留空则进入多轮交互模式")
    ap.add_argument("--path", default="", help="指定本地复习文档文件夹或单文件路径（会先执行清洗、分块与大纲提炼）")
    ap.add_argument("--skill", default="", help="可选：显式指定优先使用哪个 Skill 名称")
    ap.add_argument("--list-skills", action="store_true", help="列出当前 skills/ 目录下已发现的所有 Skill")
    ap.add_argument("--list-subagents", action="store_true", help="列出当前已挂载的所有 Subagent")
    ap.add_argument("--no-skills", action="store_true", help="对照组模式：禁用 Skill 加载")
    ap.add_argument("--no-subagents", action="store_true", help="对照组模式：禁用 Subagent 委派")
    ap.add_argument("--max-steps", type=int, default=8, help="主 Agent 最大工具步数，默认 8")
    args = ap.parse_args()

    if args.list_skills:
        skills = discover_skills()
        print(f"已发现 {len(skills)} 个 Skill：")
        for name, info in skills.items():
            print(f"  - {name}: {info['description']} ({info['path']})")
        return 0

    if args.list_subagents:
        subs = list_subagents()
        print(f"已挂载 {len(subs)} 个 Subagent：")
        for s in subs:
            print(f"  - {s['name']} ({s['role']}): {s['description']}")
            print(f"      白名单工具: {s['allowed_tools']} | max_steps={s['max_steps']}")
        return 0

    if args.path:
        ingest_path(args.path)

    from harness.runner import StudySkillHarness

    try:
        harness = StudySkillHarness(
            max_steps=args.max_steps,
            enable_skills=not args.no_skills,
            enable_subagents=not args.no_subagents,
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
        print(f"\n[主 Agent 调用链] {[t['tool'] for t in trace]}\n")
        print(ans)
        return 0

    history: list[dict] = []
    print(f"Week 12 · 个人复习 RAG + Skill + Subagent Harness 已启动（默认笔记目录：{NOTES_DIR}）")
    print("提示：可直接输入问题，或输入 `/path 你的本地路径` 动态切换复习资料，输入 exit 退出。\n")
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
        print(f"\n[主 Agent 调用链] {[t['tool'] for t in trace]}")
        print(f"\n助手：\n{ans}\n" + "-" * 50)
        history.extend([{"role": "user", "content": q}, {"role": "assistant", "content": ans}])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
