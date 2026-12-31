"""FastAPI + SSE 可视化服务：支持实时流程追踪、本地 RAG 调试、命中高亮与参数可视化配置。

启动命令（支持同一局域网访问）：
  uvicorn service.app:app --host 0.0.0.0 --port 8022
  或直接运行：python service/app.py
"""

import asyncio
import json
import sys
import threading
import time
from collections import Counter
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent.tools import local_policy_rag  # noqa: E402
from config import CHUNKS_FILE, DEEPSEEK_API_KEY, DEEPSEEK_CHAT_MODEL, RAW_DIR  # noqa: E402

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="天津市房屋维修资金联网 RAG Agent 可视化工作台")


class ChatRequest(BaseModel):
    question: str
    top_k: int = Field(default=4, ge=1, le=12)
    recall_k: int = Field(default=8, ge=1, le=30)
    rrf_k: int = Field(default=60, ge=1, le=200)
    only_active: str = Field(default="auto")  # "auto" | "true" | "false"
    use_rerank: bool = True
    max_steps: int = Field(default=5, ge=1, le=8)
    temperature: float = Field(default=0.0, ge=0.0, le=1.0)
    enable_web_search: bool = True


class RagOnlyRequest(BaseModel):
    query: str
    top_k: int = Field(default=4, ge=1, le=12)
    recall_k: int = Field(default=8, ge=1, le=30)
    rrf_k: int = Field(default=60, ge=1, le=200)
    only_active: bool = True
    use_rerank: bool = False


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/api/stats")
def stats():
    """返回本地知识库统计与模型配置状态。"""
    raw_files = sorted(p for p in RAW_DIR.iterdir() if p.is_file() and p.suffix.lower() in (".json", ".txt", ".md"))
    total_chars = 0
    status_counter: Counter = Counter()
    for p in raw_files:
        if p.suffix.lower() == ".json":
            try:
                obj = json.loads(p.read_text(encoding="utf-8"))
                total_chars += len(obj.get("content", ""))
                status_counter[obj.get("status", "ACTIVE")] += 1
            except Exception:
                pass
        else:
            total_chars += len(p.read_text(encoding="utf-8"))
            status_counter["ACTIVE"] += 1

    chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8")) if CHUNKS_FILE.exists() else []
    return {
        "raw_doc_count": len(raw_files),
        "total_chars": total_chars,
        "chunk_count": len(chunks),
        "status_counts": dict(status_counter),
        "api_key_configured": bool(DEEPSEEK_API_KEY),
        "chat_model": DEEPSEEK_CHAT_MODEL,
    }


@app.post("/api/rag_only")
def rag_only(req: RagOnlyRequest):
    """纯本地 RAG 检索调试接口（无需大模型 Key 也可实时查看双路召回、RRF 分数、命中词与原文链接）。"""
    t0 = time.perf_counter()
    res = local_policy_rag(
        query=req.query,
        top_k=req.top_k,
        only_active=req.only_active,
        recall_k=req.recall_k,
        rrf_k=req.rrf_k,
        use_rerank=req.use_rerank,
    )
    res["latency_ms"] = int((time.perf_counter() - t0) * 1000)
    return res


@app.post("/api/chat")
async def chat_stream(req: ChatRequest):
    """SSE 流式执行完整 Agent 问答，实时推送每一步思考、工具调用、命中证据与最终回复。"""
    queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def emit(event: dict) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, event)

    def worker() -> None:
        try:
            from agent.runner import RepairFundAgent

            only_active_val: bool | None
            if req.only_active == "true":
                only_active_val = True
            elif req.only_active == "false":
                only_active_val = False
            else:
                only_active_val = None

            runtime_cfg = {
                "top_k": req.top_k,
                "recall_k": req.recall_k,
                "rrf_k": req.rrf_k,
                "only_active": only_active_val,
                "use_rerank": req.use_rerank,
                "max_steps": req.max_steps,
                "temperature": req.temperature,
                "enable_web_search": req.enable_web_search,
            }
            agent = RepairFundAgent(max_steps=req.max_steps)
            agent.ask(req.question, runtime_config=runtime_cfg, emit=emit)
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


if __name__ == "__main__":
    import socket
    import uvicorn

    port = 8022
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            lan_ip = s.getsockname()[0]
    except Exception:
        lan_ip = "127.0.0.1"

    print(f"\n本机访问：   http://127.0.0.1:{port}")
    print(f"局域网访问： http://{lan_ip}:{port}\n")
    uvicorn.run(app, host="0.0.0.0", port=port)
