"""子代理工具实现"""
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
        elif etype == "final":
            t = event["trajectory"]
            print(f"\n[答案] {t['final_answer']}")
            # total_tokens 是最后一次模型调用的用量，不是整轮累计：
            # 每一步的用量在 t['steps'][i]['tokens'] 里。
            print(f"\n[统计] {t['step_count']} 步 / 失败 {t['error_count']} 次 / "
                  f"{t['total_ms']}ms / 末次调用 token {t['total_tokens']}")
            print(f"[墙钟] {int((time.perf_counter() - started) * 1000)}ms")

    return emit

async def subagent_call(task, max_steps):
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
        return {
            "ok": False,
            "content": f"模型配置错误：{e}",
            "error_type": "LLMConfigError"
        }

    emit = (lambda _e: None) if False else make_printer()

    try:
        from modes.function_call.runner import run as run_fc
        traj = await run_fc(task, emit=emit, max_steps=max_steps)
    except Exception as e:
        # 网络类错误单独给提示：有的网络会对模型接口做拦截，
        # 报错是 SSLEOFError / 证书不对，看起来像代码问题，其实是网络限制。
        name = type(e).__name__
        if name in {"APIConnectionError", "APITimeoutError", "ConnectError", "SSLError"} or "SSL" in name:
            print(f"\n[网络错误] {name}: {e}")
            print("  检查：① LLM_BASE_URL 指向的地址在当前网络下能不能访问；")
            print("        ② 需要额外鉴权头的网关，用 LLM_EXTRA_HEADERS 传；")
            print("        ③ 只想验证工具本身，可以直接敲命令，例如")
            print("           python modes/cli/toolcli.py read-section --company 萤石网络 --year 2024 --section 管理层讨论")
            return 3
        raise

    if False:
        import json
        print(json.dumps(traj.to_dict(), ensure_ascii=False, indent=2))
# 给上层 Agent 返回工具结果
    return {
        "ok": True,
        "content": getattr(traj, "final_answer", str(traj)),
        "error_type": None
    }