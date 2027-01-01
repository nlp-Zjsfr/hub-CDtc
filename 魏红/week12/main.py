# -*- coding: utf-8 -*-
"""带子代理的联网研究助手（真模型）。

  python main.py "分别查北京、上海、广州最近三天的新闻，各总结三条"
"""
import sys
import time
from datetime import datetime
from pathlib import Path

from harness.agent import ReActAgent, Tracer
from harness.llm import OpenAICompatibleLLM
from harness.subagents import SubAgentManager
from tools import build_base_toolbox

PARENT_PROMPT = """你是研究助手。今天是 {today}。
- 最近发生的事和不确定的事实要先搜索，不凭记忆回答；算数用 calculate。
- 任务里有几块互不依赖的调查时，用 spawn_agent 分给子代理同时做，再用 wait_agent 收结论。
  一件事两三步就能做完的，自己做。
- 子代理只看得到你写的 task，要写全背景、范围和要交付什么。
- 子代理没查到的部分如实说明。回答末尾列出来源网址。"""


def main():
    question = " ".join(sys.argv[1:]) or "分别查北京、上海、广州最近三天的新闻，各总结三条。"
    try:
        llm = OpenAICompatibleLLM()
    except RuntimeError as e:
        print(e)
        return 2
    tracer = Tracer()
    run_dir = Path(__file__).resolve().parent / "outputs" / time.strftime("%Y%m%d-%H%M%S")
    manager = SubAgentManager(llm, build_base_toolbox(), tracer=tracer, trace_dir=run_dir)
    parent = ReActAgent("main", llm, manager.parent_toolbox(),
                        PARENT_PROMPT.format(today=datetime.now().strftime("%Y-%m-%d")),
                        max_steps=12, tracer=tracer, inbox=manager)
    try:
        result = parent.run(question)
    finally:
        manager.cancel_all()          # 出错、Ctrl+C、正常结束，子代理都要停
    print("\n" + "=" * 60)
    print(result.answer)
    print(f"\n状态 {result.status}；主代理 {result.steps} 步，{result.seconds:.1f}s；子代理轨迹在 {run_dir}")
    return 0 if result.status in ("done", "step_limit") else 1


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
