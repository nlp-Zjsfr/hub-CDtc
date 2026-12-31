"""
Web 服务：SSE 流式推送每一步事件，前端边跑边看。

Agent 循环在独立线程里跑（LLM 调用是同步阻塞的），通过 asyncio 队列
把事件送回事件循环，前端就能「看着它一步步算」。

启动：
  cd homework
  uvicorn app:app --host 127.0.0.1 --port 8000
"""

import asyncio
import json
import threading
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

import agent

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="Agent 计算器 · Function Call")


class RunRequest(BaseModel):
    question: str
    max_steps: int = 8


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/run")
async def run(req: RunRequest):
    """SSE 流式接口：每完成一步就推一次事件，而不是等整条轨迹跑完。"""
    queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def emit(event: dict) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, event)

    def worker() -> None:
        try:
            asyncio.run(agent.run_agent(req.question, max_steps=req.max_steps, emit=emit))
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
