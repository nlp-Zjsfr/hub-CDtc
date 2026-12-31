"""
Web 服务：SSE 流式推送每一步，前端边跑边看搜索过程。

启动：
  cd homework
  uvicorn app:app --host 127.0.0.1 --port 8011
"""

import asyncio
import json
import threading
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from agent import SearchAgent

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="联网搜索 Agent")


class RunRequest(BaseModel):
    question: str
    max_steps: int = 6


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/run")
async def run(req: RunRequest):
    """SSE 流式接口：每完成一步推一次事件。"""
    queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def emit(event: dict) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, event)

    def worker() -> None:
        try:
            SearchAgent(max_steps=req.max_steps).run(req.question, emit=emit)
        except Exception as e:  # 未捕获异常必须推给前端，否则页面一直转圈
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
