#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
web_app.py —— Web Research Agent 的本地 Web 后端
==================================================

功能
----
  * 提供聊天页面：自由输入问题，实时看 agent 思考、调用 web_search、
    看搜索结果与抓取的网页正文、最后给出带来源的回答；
  * 用 NDJSON（每行一个 JSON）流式推送事件：
        start / model / tool_start / tool_result / final / error / done
  * 唯一的工具 web_search 内部调用 DeepSeek Search API 和 Fetch API。

启动（默认 8010 端口，避开 week9 的 8000）：
  cd D:\\deeplearning\\week10\\homework\\doubao\\agent
  python web_app.py
  # 打开 http://127.0.0.1:8010

  也可以：
  python -m uvicorn web_app:app --host 127.0.0.1 --port 8010

依赖：fastapi、uvicorn、openai、requests。
"""

from __future__ import annotations

import json
import queue
import sys
import threading
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

AGENT_DIR = Path(__file__).resolve().parent
if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))

from react_agent import (  # noqa: E402
    DEFAULT_BASE_URL,
    DEFAULT_COUNT,
    DEFAULT_FETCH_TOP,
    DEFAULT_MAX_CHARS,
    DEFAULT_MAX_STEPS,
    DEFAULT_MODEL,
    DeepSeekClient,
    ReActAgent,
    WebToolProvider,
    env_or_registry,
    load_web_tool,
)

WEB_DIR = AGENT_DIR / "web"
DEFAULT_PORT = 8010
MAX_STEPS_LIMIT = 12
MAX_COUNT_LIMIT = 10
MAX_FETCH_TOP_LIMIT = 5

# ── 联网工具只加载一次（进程内函数，无状态）────────────────────────────────
try:
    TOOL_MODULE = load_web_tool()
    TOOL_ERROR = ""
except Exception as exc:  # 启动时把错误留给 /api/meta 和前端提示
    TOOL_MODULE = None
    TOOL_ERROR = f"{type(exc).__name__}: {exc}"

MODEL_FLASH = env_or_registry("DEEPSEEK_MODEL_FLASH") or DEFAULT_MODEL
MODEL_PRO = env_or_registry("DEEPSEEK_MODEL_PRO")
MODELS = [MODEL_FLASH]
if MODEL_PRO and MODEL_PRO != MODEL_FLASH:
    MODELS.append(MODEL_PRO)


# ============================================================================
# 1. FastAPI 应用与静态页面
# ============================================================================

app = FastAPI(title="Web Research Agent", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


class HistoryItem(BaseModel):
    user: str = ""
    assistant: str = ""


class ChatRequest(BaseModel):
    message: str
    model: str | None = None
    max_steps: int = DEFAULT_MAX_STEPS
    count: int = DEFAULT_COUNT
    fetch_top: int = DEFAULT_FETCH_TOP
    max_chars: int = DEFAULT_MAX_CHARS
    history: list[HistoryItem] = Field(default_factory=list)


@app.get("/")
def index() -> FileResponse:
    page = WEB_DIR / "index.html"
    if not page.exists():
        raise HTTPException(status_code=500, detail="web/index.html 不存在")
    return FileResponse(page)


@app.get("/api/health")
def health() -> dict:
    return {
        "ok": True,
        "tool_ready": TOOL_MODULE is not None,
        "tool_error": TOOL_ERROR,
        "api_key_configured": bool(env_or_registry("DEEPSEEK_API_KEY")),
        "time": time.time(),
    }


@app.get("/api/meta")
def meta() -> dict:
    if TOOL_MODULE is not None:
        tools_base = TOOL_MODULE._tools_base()
    else:
        tools_base = (env_or_registry("DEEPSEEK_TOOLS_BASE_URL")
                      or env_or_registry("DEEPSEEK_BASE_URL")
                      or DEFAULT_BASE_URL)
    return {
        "ok": True,
        "models": MODELS,
        "default_model": MODELS[0],
        "default_max_steps": DEFAULT_MAX_STEPS,
        "default_count": DEFAULT_COUNT,
        "default_fetch_top": DEFAULT_FETCH_TOP,
        "default_max_chars": DEFAULT_MAX_CHARS,
        "limits": {
            "max_steps": MAX_STEPS_LIMIT,
            "count": MAX_COUNT_LIMIT,
            "fetch_top": MAX_FETCH_TOP_LIMIT,
        },
        "api_key_configured": bool(env_or_registry("DEEPSEEK_API_KEY")),
        "base_url": env_or_registry("DEEPSEEK_BASE_URL") or DEFAULT_BASE_URL,
        "tools_base_url": tools_base,
        "tool_ready": TOOL_MODULE is not None,
        "tool_error": TOOL_ERROR,
        "tool": {
            "name": "web_search",
            "label": "联网搜索与读取网页",
            "apis": [
                "POST /v1/tools/search",
                "POST /v1/tools/fetch",
            ],
            "description": (
                "一个 Function Calling 工具：query 搜索 + 可选抓取前 fetch_top 条全文；"
                "url 直接读取指定网页；返回摘要、时间、相关度和 Markdown 正文。"
            ),
        },
    }


# ============================================================================
# 2. 流式聊天接口
# ============================================================================

def _clamp(value, low: int, high: int, default: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        number = default
    return max(low, min(high, number))


def _line(event: dict) -> str:
    return json.dumps(event, ensure_ascii=False, default=str) + "\n"


@app.post("/api/chat")
def chat(req: ChatRequest):
    message = (req.message or "").strip()
    if not message:
        raise HTTPException(status_code=400, detail="message 不能为空")

    api_key = env_or_registry("DEEPSEEK_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=400,
            detail="没有 DEEPSEEK_API_KEY。请设置环境变量后重启服务。",
        )
    if TOOL_MODULE is None:
        raise HTTPException(
            status_code=500,
            detail=f"联网工具加载失败：{TOOL_ERROR}",
        )

    max_steps = _clamp(req.max_steps, 1, MAX_STEPS_LIMIT, DEFAULT_MAX_STEPS)
    count = _clamp(req.count, 1, MAX_COUNT_LIMIT, DEFAULT_COUNT)
    fetch_top = _clamp(req.fetch_top, 0, MAX_FETCH_TOP_LIMIT, DEFAULT_FETCH_TOP)
    max_chars = _clamp(req.max_chars, 500, 20000, DEFAULT_MAX_CHARS)
    model = (req.model or MODEL_FLASH).strip() or MODEL_FLASH
    base_url = env_or_registry("DEEPSEEK_BASE_URL") or DEFAULT_BASE_URL
    history = [
        {"user": item.user, "assistant": item.assistant}
        for item in (req.history or [])[-3:]
    ]

    def generate():
        started = time.time()
        events: queue.Queue = queue.Queue()

        def on_event(event: dict) -> None:
            try:
                events.put(event)
            except Exception:
                pass

        def run_agent() -> None:
            try:
                llm = DeepSeekClient(
                    api_key=api_key,
                    base_url=base_url,
                    model=model,
                    temperature=0.0,
                    max_tokens=2000,
                    enable_thinking=False,
                    timeout=120,
                )
                provider = WebToolProvider(
                    TOOL_MODULE,
                    default_count=count,
                    default_fetch_top=fetch_top,
                    default_max_chars=max_chars,
                )
                agent = ReActAgent(
                    llm=llm,
                    provider=provider,
                    max_steps=max_steps,
                    verbose=False,
                    on_event=on_event,
                )
                result = agent.run(message, history=history)
                events.put({
                    "type": "done",
                    "data": {
                        "steps": result.steps,
                        "elapsed_s": round(time.time() - started, 2),
                        "usage": result.usage,
                        "forced_summary": result.forced_summary,
                    },
                })
            except Exception as exc:  # 兜底：前端永远能收到结束事件
                events.put({
                    "type": "error",
                    "data": {"message": f"{type(exc).__name__}: {exc}"},
                })
                events.put({
                    "type": "done",
                    "data": {
                        "steps": 0,
                        "elapsed_s": round(time.time() - started, 2),
                    },
                })

        threading.Thread(target=run_agent, daemon=True).start()

        while True:
            try:
                event = events.get(timeout=15)
            except queue.Empty:
                # 心跳：避免长时间搜索/抓取被代理误判为断线
                yield _line({
                    "type": "ping",
                    "data": {"t": round(time.time() - started, 1)},
                })
                continue
            yield _line(event)
            if event.get("type") == "done":
                break

    return StreamingResponse(
        generate(),
        media_type="application/x-ndjson",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


# ============================================================================
# 3. 直接运行
# ============================================================================

def main() -> int:
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser(description="Web Research Agent 前端")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=DEFAULT_PORT, type=int)
    parser.add_argument("--log-level", default="info")
    args = parser.parse_args()

    print("=" * 72)
    print("Web Research Agent")
    print(f"  页面: http://{args.host}:{args.port}")
    print(f"  API : http://{args.host}:{args.port}/api/meta")
    print(f"  模型: {', '.join(MODELS)}")
    print(f"  工具: web_search（DeepSeek Search API + Fetch API）")
    print(f"  API key: {'已配置' if env_or_registry('DEEPSEEK_API_KEY') else '未配置'}")
    print(f"  工具加载: {'正常' if TOOL_MODULE is not None else TOOL_ERROR}")
    print("=" * 72)
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    return 0


if __name__ == "__main__":
    sys.exit(main())
