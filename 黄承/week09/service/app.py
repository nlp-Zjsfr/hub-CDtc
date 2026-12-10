"""
Web 服务：一套前端展示「工具调用」的全过程。

两种模式产出的轨迹结构完全一致（见 common/trajectory.py），所以前端不认识
「Function Call / 不给工具」这些概念，它只认识「一步」长什么样。

启动（在 res/ 目录下）：
  uvicorn service.app:app --host 127.0.0.1 --port 8000
或：
  python -m uvicorn service.app:app --port 8000
"""

import asyncio
import json
import sys
import threading
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness.react import Emit, NoToolProvider, run_agent  # noqa: E402
from tools import registry  # noqa: E402

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="智能客服知识库助手 · Agent 演示")


class RunRequest(BaseModel):
    question: str
    mode: str = "function_call"
    max_steps: int = 8


class FunctionCallProvider:
    """把工具 schema 交给模型，由模型返回结构化 tool_calls，在进程内直接调用。"""

    name = "function_call"

    def openai_tools(self) -> list[dict]:
        return registry.get_specs()

    async def call(self, tool_name: str, args: dict) -> dict:
        return registry.dispatch(tool_name, args)


def _provider(mode: str):
    return NoToolProvider() if mode == "no_tools" else FunctionCallProvider()


@app.on_event("startup")
def _warm_up() -> None:
    """
    后台预热本地语义模型：第一次检索要加载 torch/transformers（约数秒），
    放到启动后台线程里做，避免首次请求卡住。失败不影响服务（工具会给出可操作提示）。
    """
    def run() -> None:
        try:
            from tools import matcher
            matcher.warm_up()
        except Exception:
            pass

    threading.Thread(target=run, daemon=True).start()


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/tools")
def tools():
    """给前端展示可用的工具清单（名称 + 描述）。"""
    out = []
    for s in registry.get_specs():
        fn = s["function"]
        out.append({"name": fn["name"], "description": fn["description"]})
    return {"tools": out}


@app.post("/run")
async def run(req: RunRequest):
    """
    SSE 流式返回每一步。

    工具执行里含同步阻塞的模型前向，放在独立线程里跑，通过 asyncio 队列把事件
    送回事件循环。这样前端能「看着它一步步想」，而不是等十几秒弹一个结果。
    """
    queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def emit(event: dict) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, event)

    def worker() -> None:
        emit({"type": "meta", "mode": req.mode})
        try:
            provider = _provider(req.mode)
            asyncio.run(run_agent(req.question, provider, max_steps=req.max_steps, emit=emit))
        except Exception as e:  # 任何未捕获异常都要推给前端，否则页面会一直转圈
            emit({"type": "error", "message": f"{type(e).__name__}: {e}"})
        finally:
            emit({"type": "end"})

    threading.Thread(target=worker, daemon=True).start()

    async def gen():
        while True:
            event = await queue.get()
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            if event.get("type") == "end":
                break

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
