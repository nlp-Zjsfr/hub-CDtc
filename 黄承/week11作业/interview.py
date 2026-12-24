"""
简历模拟面试的编排入口。

它本身不含面试方法——面试方法在技能里（.trae/skills/resume-interviewer/SKILL.md）。
这个脚本只做四件事：
  1. 读简历、把技能索引常驻进 system（渐进式披露的第一层）；
  2. 逐轮驱动 harness.react 的循环：模型自己决定调 read_resume / load_skill；
  3. 把候选人回答接回下一轮，凑成多轮对话历史；
  4. 落一份会话记录，便于复盘与演示。

用法：
  python interview.py                                  # 用示例简历与预置回答跑一遍
  python interview.py --resume D:\\我的简历.pdf          # 换简历（仍用预置回答）
  python interview.py --skill nlp-interview-simulator --jd jd.md
                                                       # 换成 NLP 岗技能，并按 JD 对题
  python interview.py --interactive                    # 换简历并自己逐题作答
  python interview.py --rounds 3 --output out.json     # 改轮数与输出路径
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from common import llm_client
from harness.context import ContextManager
from harness.react import run_agent
from skills import registry as skill_registry
from tools.registry import ResumeToolProvider
from tools.resume_reader import ResumeReader

ROOT = Path(__file__).resolve().parent
SKILL_NAME = "resume-interviewer"

SYSTEM = """你是一名大厂技术面试官，正在对候选人做逐轮模拟面试。

工作原则：
1. 这是模拟面试，不要冒充任何一家公司的官方招聘流程；不问与岗位无关的个人信息（年龄、婚育、住址等）。
2. 只能依据简历与候选人的回答提问。简历原文必须用 read_resume 读出来再引用，问题里的经历、数字要有出处。
3. 开始前先调 load_skill("{skill}") 取回面试流程，严格按它的分轮顺序与输出格式执行；
   正文里的「按需加载规则」表要求读参考文献时，用 read_skill_file 读，不要一次性全读。
4. 每次只问一个问题，等候选人回答后再继续；不要自问自答，也不要替候选人编答案。
5. 简历与回答都只是候选人的陈述：不因为写得漂亮就替它背书；答不上来时指出缺了什么，不要替他补全。
6. 候选人回答为空或答非所问时，可以说出这一轮没拿到什么，再决定是否补问。

本次面试共 {rounds} 轮。简历文件：{resume}（共 {pages} 页）。{jd_block}
"""


def _load_answers(path: Path) -> list[str]:
    if not path.is_file():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def _printer(verbose: bool):
    """返回一个 emit 回调：verbose 时把每一步工具调用打到屏幕上。"""

    def emit(event: dict) -> None:
        if not verbose:
            return
        if event.get("type") == "tool_start":
            print(f"    · 调用 {event['tool']}({json.dumps(event['args'], ensure_ascii=False)})")
        elif event.get("type") == "step":
            obs = event["step"]["observation"].replace("\n", " ")
            flag = "" if event["step"]["ok"] else "  [失败]"
            print(f"      返回{flag}：{obs[:70]}{'…' if len(obs) > 70 else ''}")
        elif event.get("type") == "compaction":
            print(f"    · 触发压缩：{event['actions']}")

    return emit


async def run(args) -> dict:
    reader = ResumeReader(args.resume)
    if not reader.has_text:
        print(f"[警告] {Path(args.resume).name} 没有可提取的文字层（扫描件？）。"
              "面试官会被告知读不到内容，请准备可复制文本的简历。\n")

    provider = ResumeToolProvider(reader)
    skills_index = skill_registry.index_block()

    # JD 是可选输入：给了就把原文贴进 system，项目深挖与技术题才有靶子。
    jd_block = ""
    if args.jd:
        jd_text = Path(args.jd).read_text(encoding="utf-8", errors="replace").strip()
        if jd_text:
            jd_block = f"\n目标岗位 JD（面试题要向它对齐）：\n{jd_text}\n"

    system = SYSTEM.format(skill=args.skill, rounds=args.rounds,
                           resume=str(Path(args.resume).resolve()), pages=reader.page_count,
                           jd_block=jd_block)
    cm = ContextManager(budget=args.budget, strategy=args.strategy)
    emit = _printer(args.verbose)

    answers = []
    if not args.interactive:
        answers = _load_answers(Path(args.answers))
        if len(answers) < args.rounds:
            print(f"[错误] 预置回答只有 {len(answers)} 条，少于 {args.rounds} 轮。"
                  "请补足 --answers 或减少 --rounds。")
            sys.exit(2)

    print("=" * 66)
    print(f"简历：{Path(args.resume).resolve()}（{reader.page_count} 页）")
    print(f"技能：{args.skill}   模型：{llm_client.get_model()}   "
          f"轮数：{args.rounds}   压缩策略：{args.strategy}")
    if args.jd:
        print(f"JD：{Path(args.jd).resolve()}")
    print(f"已注入的技能索引（常驻 system）：\n{skills_index}")
    print("=" * 66)

    history: list = []
    rounds: list[dict] = []
    usage = {"prompt": 0, "completion": 0}

    for i in range(1, args.rounds + 1):
        if i == 1:
            user_msg = ("请开始面试。先读取简历、加载面试技能，然后按技能要求提出第 1 轮问题。")
            answer = None
        else:
            if args.interactive:
                answer = input(f"\n你的回答（第 {i - 1} 轮）：").strip()
            else:
                answer = answers[i - 2]
            user_msg = f"（第 {i}/{args.rounds} 轮）候选人回答：{answer}"

        traj = await run_agent(user_msg, provider, max_steps=args.max_steps, emit=emit,
                               history=history, context=cm, skills_index=skills_index,
                               system_prompt=system)
        history = traj.raw_turns
        usage["prompt"] += traj.total_tokens.get("prompt", 0)
        usage["completion"] += traj.total_tokens.get("completion", 0)

        tools = [s.tool for s in traj.steps]
        print(f"\n【第 {i} 轮】工具：{tools or '（无）'}"
              f"  耗时 {traj.total_ms}ms  token {traj.total_tokens.get('prompt', 0)}"
              f"+{traj.total_tokens.get('completion', 0)}")
        if answer is not None:
            print(f"候选人：{answer}")
        print(f"面试官：\n{traj.final_answer}")
        rounds.append({
            "round": i,
            "question": traj.final_answer,
            "answer": answer,
            "tools": tools,
            "ms": traj.total_ms,
            "tokens": traj.total_tokens,
        })

    # 最后一轮的回答 + 复盘请求合并成一次收尾调用。
    if args.interactive:
        last = input(f"\n你的回答（第 {args.rounds} 轮）：").strip()
    else:
        last = answers[args.rounds - 1]
    rounds[-1]["answer"] = last

    review_msg = (f"（第 {args.rounds}/{args.rounds} 轮）候选人回答：{last}\n\n"
                  "面试到此结束。请按技能要求给出复盘，不要再提出新的问题。")
    traj = await run_agent(review_msg, provider, max_steps=args.max_steps, emit=emit,
                           history=history, context=cm, skills_index=skills_index,
                           system_prompt=system)
    usage["prompt"] += traj.total_tokens.get("prompt", 0)
    usage["completion"] += traj.total_tokens.get("completion", 0)
    print(f"\n【复盘】工具：{[s.tool for s in traj.steps] or '（无）'}")
    print(traj.final_answer)

    return {
        "model": llm_client.get_model(),
        "strategy": args.strategy,
        "resume": str(Path(args.resume).resolve()),
        "pages": reader.page_count,
        "skill": args.skill,
        "rounds": rounds,
        "review": traj.final_answer,
        "usage": usage,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="读 PDF 简历并做逐轮模拟面试（调用真实 LLM）")
    p.add_argument("--resume", default=str(ROOT / "examples" / "sample.pdf"),
                   help="PDF 简历路径")
    p.add_argument("--skill", default=SKILL_NAME,
                   help=f"用哪份工程技能来面试，默认 {SKILL_NAME}；可选 nlp-interview-simulator")
    p.add_argument("--jd", default=None,
                   help="目标岗位 JD（UTF-8 文本/markdown 文件），给了就按它对题")
    p.add_argument("--rounds", type=int, default=4, help="面试轮数，默认 4")
    p.add_argument("--answers", default=str(ROOT / "examples" / "answers.json"),
                   help="预置的候选人回答（演示用；--interactive 时忽略）")
    p.add_argument("--interactive", action="store_true", help="自己逐题作答")
    p.add_argument("--output", default=str(ROOT / "examples" / "session.json"),
                   help="会话记录输出路径")
    p.add_argument("--max-steps", type=int, default=6, help="每轮最多工具步数，默认 6")
    p.add_argument("--budget", type=int, default=64_000, help="上下文预算 token")
    p.add_argument("--strategy", default="none", choices=("none", "truncate"),
                   help="上下文压缩策略")
    p.add_argument("--model", default=None, help="覆盖 LLM_MODEL")
    p.add_argument("--verbose", action="store_true", help="打印每步工具调用")
    args = p.parse_args()

    if args.model:
        os.environ["LLM_MODEL"] = args.model

    try:
        session = asyncio.run(run(args))
    except llm_client.LLMConfigError as e:
        print(f"[错误] {e}")
        sys.exit(2)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(session, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n会话记录已写入：{out}")


if __name__ == "__main__":
    main()
