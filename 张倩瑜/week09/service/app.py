"""网页入口。一套页面看 Function Call 和 CLI 的同构轨迹。"""

from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from common.llm_client import describe_config
from common.paths import BI_CKPT, CROSS_CKPT, IE_CKPT, RISK_ENGINE
from tools.joern_flow import _joern_bin
from tools.kotlin_index import class_names

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="Data Lineage Finder")


class RunRequest(BaseModel):
    question: str
    mode: str = "function_call"
    max_steps: int = 8
    mock: bool = False


def _run_mode(mode: str, question: str, emit, max_steps: int):
    if mode == "no_tools":
        from harness.react import run_agent
        from harness.react import NoToolProvider
        return asyncio.run(run_agent(question, NoToolProvider(), max_steps=max_steps, emit=emit))
    from modes.cli.runner import run as run_cli
    from modes.function_call.runner import run as run_fc
    target = run_cli if mode == "cli" else run_fc
    return asyncio.run(target(question, emit=emit, max_steps=max_steps))


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    llm = describe_config()
    return {
        "ok": True,
        "llm": llm,
        "joern": bool(_joern_bin()),
        "classes": len(class_names()),
        "repo": str(RISK_ENGINE),
        "checkpoints": {
            "ie": IE_CKPT.is_file(),
            "biencoder": BI_CKPT.is_file(),
            "crossencoder": CROSS_CKPT.is_file(),
        },
    }


@app.post("/run")
async def run(req: RunRequest):
    queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def emit(event: dict) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, event)

    def worker() -> None:
        emit({"type": "meta", "mock": req.mock, "llm": describe_config()})
        try:
            if req.mock:
                from service.offline import run_offline
                run_offline(req.question, emit)
            else:
                _run_mode(req.mode, req.question, emit, req.max_steps)
        except Exception as e:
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
