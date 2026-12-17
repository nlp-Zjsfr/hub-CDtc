"""
Web 服务：给前端演示台提供接口，把 Agent 的 ReAct 轨迹「边跑边推」。

为什么不用「POST 一次、等结果」：
  这个 Agent 的价值一半在「答案」，一半在「它是怎么查到的」——
  先搜了什么词、为什么又跳去读正文、哪一步失败了、失败后怎么改道。
  等整条轨迹跑完再一次性返回，这些过程全被藏进黑盒。
  所以这里用 SSE（Server-Sent Events）把每一步的事件实时推给浏览器，
  页面上是「看着它一步步查」，而不是转圈等一个 JSON。

接口：
  GET  /                演示台页面
  GET  /api/meta        工具清单 / 可选模式 / 模型配置状态（页面初始化用）
  GET  /api/ask         SSE：跑一次问答，流式推送 start / tool_start / step / final / error
  POST /api/tool        单独试跑一个工具（不经过模型，用于验证工具本身）

启动（在「作业」目录下）：
  ..\\.venv\\Scripts\\python.exe -m uvicorn service.app:app --host 127.0.0.1 --port 8000
然后浏览器打开 http://127.0.0.1:8000
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# 三种模式的 runner 都用「作业/」为根来定位自己的文件，这里先把根塞进 sys.path。
sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI, Query  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse  # noqa: E402

from common import llm_client  # noqa: E402
from tools import registry  # noqa: E402

STATIC_DIR = Path(__file__).parent / "static"

MODES = ("function_call", "cli", "mcp")

app = FastAPI(title="联网调研 Agent · 演示台")


def _pick_runner(mode: str):
    """按接入方式取出对应的 run 协程。三者的签名一致，循环之外只认这一个入口。"""
    if mode == "function_call":
        from modes.function_call.runner import run
        return run
    if mode == "cli":
        from modes.cli.runner import run
        return run
    # MCP 的 stdio 客户端是异步的，入口叫 run_async（run 是给命令行用的同步壳）
    from modes.mcp.runner import run_async
    return run_async


def _sse(payload: dict) -> str:
    """SSE 帧：data 行 + 空行分隔。ensure_ascii=False 保证中文可读。"""
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


# ---------------------------------------------------------------- 页面与元信息

@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/meta")
def meta():
    """页面初始化：拿到工具清单、可选模式、模型是否配好，才好决定怎么提示用户。"""
    return {
        "modes": [
            {"id": "function_call", "label": "Function Call", "hint": "schema 交给模型，返回结构化调用"},
            {"id": "cli", "label": "CLI", "hint": "只给 run_cli，模型自己拼命令，靠白名单守边界"},
            {"id": "mcp", "label": "MCP", "hint": "工具由独立进程经协议声明，与 Agent 解耦"},
        ],
        "tools": registry.get_specs(),
        "llm_configured": llm_client.is_configured(),
        "model": llm_client.get_model(),
        "base_url": os.getenv("LLM_BASE_URL", llm_client.DEFAULT_BASE_URL),
    }


# ---------------------------------------------------------------- 跑一次问答（SSE）

@app.get("/api/ask")
async def ask(
    question: str = Query(..., description="要问的问题"),
    mode: str = Query("function_call"),
    max_steps: int = Query(8, ge=1, le=20),
    mock: bool = Query(False, description="离线模式：工具回放录制样例"),
):
    question = (question or "").strip()
    if not question:
        return JSONResponse({"error": "问题不能为空"}, status_code=400)
    if mode not in MODES:
        mode = "function_call"

    async def stream():
        # 先把「明显跑不起来」的原因说清楚，而不是等模型层抛一段 traceback——
        # 页面上看到一句「去设 LLM_API_KEY」比一堆栈有用得多。
        if not llm_client.is_configured():
            yield _sse({
                "type": "error",
                "message": ("未配置模型 API Key。请设置环境变量 LLM_API_KEY（或 DEEPSEEK_API_KEY）"
                            "后重启服务。"),
            })
            return

        queue: asyncio.Queue = asyncio.Queue()

        # mock 开关是读进程环境变量的（工具与 MCP 子进程都认它）。
        # 单用户演示场景下够用；跑完在 finally 里还原，避免影响下一次请求。
        old_mock = os.environ.get("TOOLS_MOCK")
        if mock:
            os.environ["TOOLS_MOCK"] = "1"

        def emit(event: dict) -> None:
            # 事件在同一事件循环里产生，put_nowait 非阻塞且线程安全（同线程）。
            queue.put_nowait(event)

        async def drive() -> None:
            try:
                runner = _pick_runner(mode)
                await runner(question, emit=emit, max_steps=max_steps)
            except Exception as exc:  # noqa: BLE001 - 任何异常都要变成页面可见的一条错误
                queue.put_nowait({"type": "error",
                                  "message": f"{type(exc).__name__}: {exc}"})
            finally:
                queue.put_nowait(None)  # 结束哨兵

        task = asyncio.create_task(drive())
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield _sse(item)
        finally:
            if not task.done():
                task.cancel()
            if old_mock is None:
                os.environ.pop("TOOLS_MOCK", None)
            else:
                os.environ["TOOLS_MOCK"] = old_mock

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",   # 有反代时禁用缓冲，否则 SSE 会被攒着不发
        },
    )


# ---------------------------------------------------------------- 单独试跑工具

@app.post("/api/tool")
async def run_tool(payload: dict):
    """
    不经过模型，直接执行一个工具。

    用途：怀疑「模型选错了工具」之前，先排除「工具本身坏了」。
    前端侧边栏点一下就能看到原始返回，和 Agent 轨迹里的观察对照。
    """
    name = (payload or {}).get("name", "")
    args = (payload or {}).get("args") or {}
    mock = bool((payload or {}).get("mock"))

    old_mock = os.environ.get("TOOLS_MOCK")
    if mock:
        os.environ["TOOLS_MOCK"] = "1"
    try:
        # dispatch 是同步的（内部走 requests，会阻塞），丢到线程里跑，别卡住事件循环。
        result = await asyncio.to_thread(registry.dispatch, name, args)
    finally:
        if old_mock is None:
            os.environ.pop("TOOLS_MOCK", None)
        else:
            os.environ["TOOLS_MOCK"] = old_mock
    return result
