"""网页。检索和图查询不需要密钥；对话走 DeepSeek。"""

from __future__ import annotations

import asyncio
import json
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from common.llm_client import describe_config
from tools import registry

STATIC = Path(__file__).parent / "static"
app = FastAPI(title="Credit and market risk regulation")


class SearchRequest(BaseModel):
    query: str
    family: str = ""
    regulator: str = ""
    mode: str = "hybrid"
    include_scheduled: bool = False


class GraphRequest(BaseModel):
    op: str
    start: str = ""
    goal: str = ""
    node: str = ""
    rel: str = ""
    src: str = ""
    dst: str = ""
    as_of: str = "2026-12-18"


class RunRequest(BaseModel):
    question: str
    max_steps: int = 6


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health():
    chunks = ROOT / "data" / "reg" / "chunks.json"
    edges = ROOT / "data" / "reg" / "graph" / "edges.jsonl"
    n_chunks = 0
    n_edges = 0
    if chunks.is_file():
        n_chunks = len(json.loads(chunks.read_text(encoding="utf-8")))
    if edges.is_file():
        n_edges = sum(1 for line in edges.read_text(encoding="utf-8").splitlines() if line.strip())
    return {"ok": True, "llm": describe_config(), "chunks": n_chunks, "edges": n_edges}


@app.post("/search")
def search(req: SearchRequest):
    return registry.dispatch("search_regulation", req.model_dump())


@app.post("/graph")
def graph(req: GraphRequest):
    return registry.dispatch("query_graph", {k: v for k, v in req.model_dump().items() if v != ""})


@app.post("/run")
async def run(req: RunRequest):
    queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def emit(event: dict) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, event)

    def worker() -> None:
        try:
            from modes.function_call.runner import run as run_fc
            asyncio.run(run_fc(req.question, emit=emit, max_steps=req.max_steps))
        except Exception as exc:
            emit({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
        finally:
            emit({"type": "end"})

    threading.Thread(target=worker, daemon=True).start()

    async def gen():
        while True:
            event = await queue.get()
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            if event.get("type") == "end":
                break

    return StreamingResponse(gen(), media_type="text/event-stream")
