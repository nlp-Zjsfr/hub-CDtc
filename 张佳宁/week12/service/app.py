"""Week 12 FastAPI + SSE 可视化工作台后端（支持 Skill + Subagent 嵌套轨迹推送 + 局域网访问）。

启动命令：
  python service/app.py
  或 uvicorn service.app:app --host 0.0.0.0 --port 8024
"""

import asyncio
import json
import sys
import threading
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import DEEPSEEK_API_KEY, NOTES_DIR  # noqa: E402
from harness.skill_loader import discover_skills  # noqa: E402
from harness.subagents import list_subagents  # noqa: E402
from harness.tools import tool_ingest_local_path  # noqa: E402
from pipeline.ingestor import OUTLINE_JSON_FILE, OUTLINE_MD_FILE  # noqa: E402

STATIC_DIR = Path(__file__).parent / "static"
app = FastAPI(title="Week 12 · 个人复习 RAG + Skill + Subagent 工作台")


class IngestRequest(BaseModel):
    path: str


class ChatRequest(BaseModel):
    question: str
    skill: str = ""
    enable_skills: bool = True
    enable_subagents: bool = True
    max_steps: int = Field(default=8, ge=1, le=12)


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/api/skills")
def get_skills():
    skills = discover_skills()
    return {
        "api_key_configured": bool(DEEPSEEK_API_KEY),
        "default_notes_dir": str(NOTES_DIR),
        "skills": [
            {"name": v["name"], "description": v["description"], "path": v["path"], "body": v["body"]}
            for v in skills.values()
        ],
    }


@app.get("/api/subagents")
def get_subagents():
    return {"subagents": list_subagents()}


@app.get("/api/outline")
def get_outline():
    if not OUTLINE_JSON_FILE.exists():
        return {"exists": False, "outline_md": "", "data": None}
    return {
        "exists": True,
        "outline_md": OUTLINE_MD_FILE.read_text(encoding="utf-8") if OUTLINE_MD_FILE.exists() else "",
        "data": json.loads(OUTLINE_JSON_FILE.read_text(encoding="utf-8")),
    }


@app.post("/api/ingest")
def ingest(req: IngestRequest):
    res = tool_ingest_local_path(req.path)
    if res.get("ok") and OUTLINE_JSON_FILE.exists():
        res["data"] = json.loads(OUTLINE_JSON_FILE.read_text(encoding="utf-8"))
        res["outline_md"] = OUTLINE_MD_FILE.read_text(encoding="utf-8")
    return res


@app.post("/api/chat")
async def chat_stream(req: ChatRequest):
    queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def emit(event: dict) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, event)

    def worker() -> None:
        try:
            from harness.runner import StudySkillHarness

            q = req.question.strip()
            if req.skill and req.enable_skills:
                q = f"请优先使用 `{req.skill}` 这个 Skill 来完成以下任务：{q}"
            harness = StudySkillHarness(
                max_steps=req.max_steps,
                enable_skills=req.enable_skills,
                enable_subagents=req.enable_subagents,
            )
            harness.run(q, verbose=False, emit=emit)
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

    port = 8024
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            lan_ip = s.getsockname()[0]
    except Exception:
        lan_ip = "127.0.0.1"

    print(f"\n本机访问：   http://127.0.0.1:{port}")
    print(f"局域网访问： http://{lan_ip}:{port}\n")
    uvicorn.run(app, host="0.0.0.0", port=port)
