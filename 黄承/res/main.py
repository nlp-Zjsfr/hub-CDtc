"""
命令行入口：在终端里跑一次 Agent 问答，并打印轨迹。

用法（在 res/ 目录下）：
  python main.py "退款一般多久能到账？"
  python main.py "我忘记密码了怎么办" --mode no_tools
  python main.py "帮我建个投诉工单，联系13800000000" --json

两种模式共用同一套工具、同一个循环、同一份轨迹。
"""

import argparse
import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

MODES = ("function_call", "no_tools")


def make_printer():
    """命令行下的轨迹打印：每步一行，失败步骤标出 error_type。"""
    started = time.perf_counter()

    def emit(event: dict) -> None:
        etype = event.get("type")
        if etype == "start":
            print(f"\n[模式] {event['mode']}    [工具] {', '.join(event['tools']) or '（无）'}\n")
        elif etype == "tool_start":
            print(f"  → 第 {event['step']} 步  {event['tool']}  {event.get('args') or {}}")
        elif etype == "step":
            s = event["step"]
            flag = "OK " if s["ok"] else f"ERR({s['error_type']})"
            body = (s["observation"] or "").replace("\n", " | ")
            print(f"    [{flag}] {s['latency_ms']:>5}ms  {body[:160]}")
        elif etype == "final":
            t = event["trajectory"]
            print(f"\n[答案] {t['final_answer']}")
            print(f"\n[统计] {t['step_count']} 步 / 失败 {t['error_count']} 次 / {t['total_ms']}ms / token {t['total_tokens']}")
            print(f"[墙钟] {int((time.perf_counter() - started) * 1000)}ms")

    return emit


def main() -> int:
    parser = argparse.ArgumentParser(description="智能客服知识库助手 · 命令行")
    parser.add_argument("question", help="要问的问题")
    parser.add_argument("--mode", choices=MODES, default="function_call")
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--json", action="store_true", help="只输出最终轨迹 JSON")
    args = parser.parse_args()

    # 先确认模型配置配好了：客户端是懒加载的，不预检的话「没配 Key」会在十几层
    # 调用栈之后才炸，看到的是一堆 traceback。
    from common import llm_client

    try:
        llm_client.get_client()
    except llm_client.LLMConfigError as e:
        print(f"[配置错误] {e}")
        print('  Windows PowerShell:  $env:LLM_API_KEY = "sk-xxxx"   # 或 $env:DEEPSEEK_API_KEY = "sk-xxxx"')
        print("  macOS / Linux:       export LLM_API_KEY=sk-xxxx")
        return 2

    from harness.react import NoToolProvider, run_agent
    from service.app import FunctionCallProvider

    provider = NoToolProvider() if args.mode == "no_tools" else FunctionCallProvider()
    emit = (lambda _e: None) if args.json else make_printer()

    try:
        traj = asyncio.run(run_agent(args.question, provider, max_steps=args.max_steps, emit=emit))
    except Exception as e:
        name = type(e).__name__
        if name in {"APIConnectionError", "APITimeoutError", "ConnectError", "SSLError"} or "SSL" in name:
            print(f"\n[网络错误] {name}: {e}")
            print("  检查 LLM_BASE_URL 是否可访问；需要额外鉴权头的网关用 LLM_EXTRA_HEADERS 传。")
            return 3
        raise

    if args.json:
        import json
        print(json.dumps(traj.to_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
