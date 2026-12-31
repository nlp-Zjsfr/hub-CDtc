"""
命令行入口：在终端里跑一次联网搜索问答。

用法：
  python main.py "现在国际金价多少？折合人民币每克多少？"
  python main.py "英伟达市值首次突破 4 万亿美元是哪天？" --max-steps 8
"""

import argparse
import sys

from agent import SearchAgent
from llm import LLMConfigError, get_model


def make_printer() -> callable:
    def emit(event: dict) -> None:
        etype = event.get("type")
        if etype == "start":
            print(f"\n[工具] {', '.join(event['tools'])}\n")
        elif etype == "tool_start":
            args = event.get("args") or {}
            detail = args.get("query") or args.get("task") or ""
            arrow = "      ↳ " if event.get("parent_call_id") else "  → "
            print(f"{arrow}第 {event['step']} 步  {event.get('tool', '')}：{detail}")
        elif etype == "step":
            s = event["step"]
            body = (s.get("observation") or "").replace("\n", " | ")
            arrow = "        ↳ " if s.get("parent_call_id") else "    ← "
            print(f"{arrow}{body[:180]}")
        elif etype == "final":
            print(f"\n[答案]\n{event['answer']}")
            if event.get("sources"):
                print(f"\n[实际搜到的来源] {len(event['sources'])} 条：")
                for i, url in enumerate(event["sources"], 1):
                    print(f"  [{i}] {url}")
    return emit


def main() -> int:
    parser = argparse.ArgumentParser(description="联网搜索 Agent（DeepSeek Search）")
    parser.add_argument("question", help="要搜索的问题")
    parser.add_argument("--max-steps", type=int, default=6, help="最多几次工具调用")
    args = parser.parse_args()

    print(f"模型：{get_model()}")
    try:
        SearchAgent(max_steps=args.max_steps).run(args.question, emit=make_printer())
    except LLMConfigError as e:
        print(f"\n[配置缺失] {e}")
        print('  PowerShell:  $env:LLM_API_KEY = "sk-xxxx"')
        print('  macOS/Linux: export LLM_API_KEY=sk-xxxx')
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
