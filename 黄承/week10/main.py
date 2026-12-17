"""
统一入口：在终端里跑一次联网调研 Agent，并打印整条轨迹。

用法：
  python main.py "DeepSeek 最新发布了什么模型"
  python main.py "帮我算一下 1234 比 987 增长了多少百分比" --mode function_call
  python main.py "今天微博热搜第一是什么" --mode cli
  python main.py "介绍一下上海今天的天气" --mode mcp

三种模式共用同一套工具、同一个循环、同一份轨迹，差别只在「工具怎么接进来」。
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

MODES = ("function_call", "cli", "mcp")


def make_printer():
    """命令行下的轨迹打印：每步一行，失败步骤标出 error_type。"""
    started = time.perf_counter()

    def emit(event: dict) -> None:
        etype = event.get("type")
        if etype == "start":
            print(f"\n[模式] {event['mode']}    [工具] {', '.join(event['tools'])}\n")
        elif etype == "tool_start":
            print(f"  → 第 {event['step']} 步  {event['tool']}  {event.get('args') or {}}")
        elif etype == "step":
            s = event["step"]
            flag = "OK " if s["ok"] else f"ERR({s['error_type']})"
            body = (s["observation"] or "").replace("\n", " | ")
            print(f"    [{flag}] {s['latency_ms']:>5}ms  {body[:160]}")
        elif etype == "final":
            t = event["trajectory"]
            print(f"\n[答案] {t['final_answer']}\n")
            print(f"[统计] {t['step_count']} 步 / 失败 {t['error_count']} 次 / "
                  f"{t['total_ms']}ms / token {t['total_tokens']}")
            print(f"[墙钟] {int((time.perf_counter() - started) * 1000)}ms")

    return emit


def main() -> int:
    parser = argparse.ArgumentParser(description="联网调研 Agent 命令行")
    parser.add_argument("question", help="要问的问题")
    parser.add_argument("--mode", choices=MODES, default="function_call")
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--mock", action="store_true",
                        help="离线模式：工具改为回放录制好的真实响应，不联网")
    parser.add_argument("--json", action="store_true", help="只输出最终轨迹 JSON")
    args = parser.parse_args()

    # mock 由环境变量控制：registry 在调用时读取，所以不用把开关透传到每个工具里。
    if args.mock:
        import os
        os.environ["TOOLS_MOCK"] = "1"
        print("[离线模式] 工具将回放 tools/fixtures.json 中的录制样例，不联网\n")

    # 先确认模型配置有没有配好。客户端是懒加载的：不预检的话，
    # 「没配 Key」会在十几层调用栈之后才炸，学生看到的是一段 traceback——
    # 其实只需要一句「去设环境变量」。
    from common import llm_client

    try:
        llm_client.get_client()
    except llm_client.LLMConfigError as exc:
        print(f"[配置错误] {exc}")
        print("  Windows PowerShell:  $env:LLM_API_KEY = \"sk-xxxx\"")
        print("  macOS / Linux:       export LLM_API_KEY=sk-xxxx")
        return 2

    emit = (lambda _e: None) if args.json else make_printer()

    try:
        if args.mode == "function_call":
            from modes.function_call.runner import run as run_fc
            traj = asyncio.run(run_fc(args.question, emit=emit, max_steps=args.max_steps))
        elif args.mode == "cli":
            from modes.cli.runner import run as run_cli
            traj = asyncio.run(run_cli(args.question, emit=emit, max_steps=args.max_steps))
        else:
            from modes.mcp.runner import run as run_mcp
            traj = run_mcp(args.question, emit=emit, max_steps=args.max_steps)
    except Exception as exc:  # noqa: BLE001
        # 网络类错误单独给提示：公司网络做 TLS 中间人时，
        # 报错是 SSLEOFError / 证书不对，看起来像代码问题，其实是网络限制。
        name = type(exc).__name__
        if name in {"APIConnectionError", "APITimeoutError", "ConnectError", "SSLError"} or "SSL" in name:
            print(f"\n[网络错误] {name}: {exc}")
            print("  检查：① LLM_BASE_URL 是否可达（公司网络可能做 TLS 中间人）；")
            print("        ② 需要额外鉴权头的网关，用 LLM_EXTRA_HEADERS 传；")
            print("        ③ 只想验证流程可加 --mock（工具走离线样例，但模型调用仍需联网）。")
            return 3
        raise

    if args.json:
        import json
        print(json.dumps(traj.to_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
