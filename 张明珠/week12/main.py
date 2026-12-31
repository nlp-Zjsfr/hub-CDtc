"""
统一入口：在终端里跑一次 Agent 问答，并打印轨迹。

三个查询工具：search_report（年报检索）、query_graph（图谱查询）、web_search（联网搜索）。
主 Agent 还可以用 spawn_subagent 派发子 Agent（一次问答最多 3 个，子 Agent 不能再派发）。

用法：
  python main.py "萤石网络2024年的营业收入是多少"
  python main.py "萤石网络的间接控股股东是谁"
  python main.py "海康威视最近有什么新动态"
  python main.py "问题" --max-steps 6
  python main.py "问题" --json
"""

import argparse
import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def make_printer() -> callable:
    """命令行下的轨迹打印：每步一行，失败步骤标出 error_type。"""
    started = time.perf_counter()

    def emit(event: dict) -> None:
        etype = event.get("type")
        if etype == "start":
            print(f"\n[模式] {event['mode']}    [工具] {', '.join(event['tools'])}\n")
        elif etype == "tool_start":
            args = event.get("args") or {}
            print(f"  → 第 {event['step']} 步  {event['tool']}  {args}")
        elif etype == "step":
            s = event["step"]
            flag = "OK " if s["ok"] else f"ERR({s['error_type']})"
            body = (s["observation"] or "").replace("\n", " | ")
            print(f"    [{flag}] {s['latency_ms']:>5}ms  {body[:160]}")
        elif etype == "subagent_start":
            print(f"\n  ┌─ 子 Agent #{event['subagent']} 开始（最多再派 {event['remaining']} 个）："
                  f"{(event.get('task') or '')[:120]}")
        elif etype == "subagent_tool_start":
            args = event.get("args") or {}
            print(f"    │ 子 {event['subagent']} → 第 {event['step']} 步  {event['tool']}  {args}")
        elif etype == "subagent_step":
            s = event["step"]
            flag = "OK " if s["ok"] else f"ERR({s['error_type']})"
            body = (s["observation"] or "").replace("\n", " | ")
            print(f"    │ [{flag}] {s['latency_ms']:>5}ms  {body[:160]}")
        elif etype == "subagent_end":
            ans = (event.get("answer") or event.get("error") or "").replace("\n", " | ")
            print(f"  └─ 子 Agent #{event['subagent']} 结束（{event.get('latency_ms', 0)}ms）：{ans[:160]}")
        elif etype == "final":
            t = event["trajectory"]
            print(f"\n[答案] {t['final_answer']}")
            print(f"\n[统计] {t['step_count']} 步 / 失败 {t['error_count']} 次 / "
                  f"子 Agent {t.get('subagent_count', 0)} 个 / "
                  f"{t['total_ms']}ms / token {t['total_tokens']}")
            print(f"[墙钟] {int((time.perf_counter() - started) * 1000)}ms")

    return emit


def main() -> int:
    parser = argparse.ArgumentParser(
        description="投研 Agent 命令行（查询工具：search_report / query_graph / web_search；"
                    "主 Agent 另可调用 spawn_subagent，最多 3 个子 Agent）"
    )
    parser.add_argument("question", help="要问的问题")
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--json", action="store_true", help="只输出最终轨迹 JSON")
    args = parser.parse_args()

    # 先确认模型配置有没有配好。
    # 客户端是懒加载的：不预检的话，「没配 Key」会在十几层调用栈之后才炸，
    # 学生看到的是 traceback —— 其实只需要一句「去设环境变量」。
    from common import llm_client

    try:
        llm_client.get_client()
    except llm_client.LLMConfigError as e:
        print(f"[配置错误] {e}")
        print("  Windows PowerShell:  $env:LLM_API_KEY = \"sk-xxxx\"")
        print("  macOS / Linux:       export LLM_API_KEY=sk-xxxx")
        return 2

    emit = (lambda _e: None) if args.json else make_printer()

    try:
        from modes.function_call.runner import run as run_fc
        traj = asyncio.run(run_fc(args.question, emit=emit, max_steps=args.max_steps))
    except Exception as e:
        # 网络类错误单独给提示：公司网络对 api.deepseek.com 做 TLS 中间人时，
        # 报错是 SSLEOFError / 证书不对，看起来像代码问题，其实是网络限制。
        name = type(e).__name__
        if name in {"APIConnectionError", "APITimeoutError", "ConnectError", "SSLError"} or "SSL" in name:
            print(f"\n[网络错误] {name}: {e}")
            print("  检查：① LLM_BASE_URL 是否能访问（公司网络可能对 api.deepseek.com 做 TLS 中间人）；")
            print("        ② 需要额外鉴权头的网关，用 LLM_EXTRA_HEADERS 传；")
            print("        ③ web_search 走 DEEPSEEK_SEARCH_BASE_URL（默认 https://api.deepseek.com）。")
            return 3
        raise

    if args.json:
        import json
        print(json.dumps(traj.to_dict(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
