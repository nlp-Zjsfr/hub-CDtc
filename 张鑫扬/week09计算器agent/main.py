"""
命令行入口：在终端里跑一次 Agent 计算问答。

用法：
  python main.py "计算 (3+5)*12/4"
  python main.py "1234 乘以 5678" --max-steps 6
"""

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import agent
from llm_client import LLMConfigError, get_client


def make_printer() -> callable:
    """命令行下的轨迹打印：每步一行，失败步骤标出 error_type。"""
    def emit(event: dict) -> None:
        etype = event.get("type")
        if etype == "start":
            print(f"[工具] {', '.join(event['tools'])}\n")
        elif etype == "tool_start":
            print(f"  → 第 {event['step']} 步  {event['tool']}  {event['args']}")
        elif etype == "step":
            s = event["step"]
            flag = "OK " if s["ok"] else f"ERR({s['error_type']})"
            print(f"    [{flag}] {s['latency_ms']:>5}ms  {s['observation']}")
        elif etype == "final":
            t = event["trajectory"]
            print(f"\n[答案] {t['final_answer']}")
            print(f"[统计] {t['step_count']} 步 / 失败 {t['error_count']} 次 / "
                  f"{t['total_ms']}ms / token {t['total_tokens'].get('prompt', 0)}"
                  f"+{t['total_tokens'].get('completion', 0)}")

    return emit


def main() -> int:
    parser = argparse.ArgumentParser(description="Agent 计算器（Function Call 版）")
    parser.add_argument("question", help="要计算的算式或自然语言问题")
    parser.add_argument("--max-steps", type=int, default=8)
    args = parser.parse_args()

    # 先确认模型配置有没有配好，避免「没配 Key」在十几层调用栈之后才炸
    try:
        get_client()
    except LLMConfigError as e:
        print(f"[配置错误] {e}")
        print('  Windows PowerShell:  $env:LLM_API_KEY = "sk-xxxx"')
        print("  macOS / Linux:       export LLM_API_KEY=sk-xxxx")
        return 2

    asyncio.run(agent.run_agent(args.question, max_steps=args.max_steps, emit=make_printer()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
