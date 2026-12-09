#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
web_app.py —— ReAct Agent 的本地 Web 前端后端
================================================

功能
----
  * 提供聊天页面：自由输入任务，实时看到 ReAct 的每一步；
  * 用 NDJSON（每行一个 JSON）流式推送事件：
        start / model / action / observation / tool_call / final / error / done
  * 前端可清楚区分：
        - text_similarity：CLI 模式（独立 Python 子进程）
        - calculate：Function Calling 模式（DeepSeek 原生 tool_calls）
  * 静态页面在 ./web/ 下，由 FastAPI 直接托管。

启动
----
  cd D:\\deeplearning\\week9\\homework\\agent
  python web_app.py
  # 然后打开 http://127.0.0.1:8000

  也可以：
  python -m uvicorn web_app:app --host 127.0.0.1 --port 8000

依赖：fastapi、uvicorn、openai（以及 agent/tools 原有依赖）。
"""

from __future__ import annotations

import json
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# ── 保证能 import 同目录下的 react_agent.py ──────────────────────────────────
AGENT_DIR = Path(__file__).resolve().parent
if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))

from react_agent import (  # noqa: E402
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    AgentError,
    DeepSeekClient,
    ReActAgent,
    ToolRuntime,
    TraceEvent,
    env_or_registry,
    load_calculator_module,
)

WEB_DIR = AGENT_DIR / "web"
TOOL_CLI = AGENT_DIR.parent / "tools" / "text_similarity_cli.py"
TOOLS_DIR = TOOL_CLI.parent

# ============================================================================
# 1. 启动时加载工具元数据
# ============================================================================

DEFAULT_MAX_STEPS = 8

FALLBACK_METHODS = [
    {"method": "auto", "label": "自动（CrossEncoder 优先）", "family": "策略",
     "available": True, "reason": "",
     "description": "让 agent 自己选；工具默认 CrossEncoder 优先，缺 checkpoint 时退回 BM25"},
    {"method": "all", "label": "全部方法 + 多数投票", "family": "策略",
     "available": True, "reason": "",
     "description": "在同一进程里跑 edit/tfidf/bm25/biencoder/crossencoder，再多数投票；较慢"},
    {"method": "crossencoder", "label": "CrossEncoder", "family": "交互型",
     "available": True, "reason": "", "description": "测试集 F1 最高，推荐"},
    {"method": "biencoder", "label": "BiEncoder(cosine)", "family": "表示型双塔",
     "available": True, "reason": "", "description": "双塔句向量余弦"},
    {"method": "biencoder_triplet", "label": "BiEncoder(triplet)", "family": "表示型双塔",
     "available": True, "reason": "", "description": "triplet + 难负例训练"},
    {"method": "bm25", "label": "BM25", "family": "词面基线",
     "available": True, "reason": "", "description": "快速词面方法"},
    {"method": "tfidf", "label": "TF-IDF(char 1-3)", "family": "词面基线",
     "available": True, "reason": "", "description": "字符 n-gram 余弦"},
    {"method": "edit", "label": "编辑距离", "family": "词面基线",
     "available": True, "reason": "", "description": "归一化 Levenshtein，最快"},
    {"method": "llm", "label": "DeepSeek zero-shot", "family": "大模型",
     "available": True, "reason": "", "description": "再调用一次 DeepSeek 判断"},
]

METHOD_ORDER = ["crossencoder", "biencoder", "biencoder_triplet",
                "bm25", "tfidf", "edit", "llm"]


def _load_methods_meta() -> list[dict]:
    """调用 CLI 的 --list-methods --json，拿到方法、可用性和说明。"""
    if not TOOL_CLI.exists():
        return list(FALLBACK_METHODS)

    command = [sys.executable, str(TOOL_CLI), "--list-methods", "--json"]
    try:
        completed = subprocess.run(
            command, cwd=str(TOOLS_DIR), capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=60,
        )
        payload = json.loads(completed.stdout)
        raw = payload.get("methods") or []
        by_name = {item["method"]: item for item in raw if "method" in item}
        ordered = []
        for name in METHOD_ORDER:
            if name in by_name:
                ordered.append(by_name[name])
        ordered.extend(item for name, item in by_name.items()
                       if name not in METHOD_ORDER)
        strategy = [item for item in FALLBACK_METHODS
                    if item["method"] in ("auto", "all")]
        return strategy + ordered
    except Exception:
        return list(FALLBACK_METHODS)


METHODS_META = _load_methods_meta()
MODEL_FALLBACK = env_or_registry("DEEPSEEK_MODEL_FLASH") or DEFAULT_MODEL
MODEL_PRO = env_or_registry("DEEPSEEK_MODEL_PRO")
MODELS = [MODEL_FALLBACK]
if MODEL_PRO and MODEL_PRO != MODEL_FALLBACK:
    MODELS.append(MODEL_PRO)

try:
    CALCULATOR = load_calculator_module()
    CALCULATOR_ERROR = ""
except Exception as exc:  # 启动时把错误留给 /api/meta 和前端提示
    CALCULATOR = None
    CALCULATOR_ERROR = f"{type(exc).__name__}: {exc}"


# ============================================================================
# 2. FastAPI 应用与静态页面
# ============================================================================

app = FastAPI(title="ReAct Agent Playground", version="1.0.0")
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
    method: str = "auto"
    max_steps: int = DEFAULT_MAX_STEPS
    model: str | None = None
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
        "calculator_ready": CALCULATOR is not None,
        "calculator_error": CALCULATOR_ERROR,
        "api_key_configured": bool(env_or_registry("DEEPSEEK_API_KEY")),
        "methods": len(METHODS_META),
        "time": time.time(),
    }


@app.get("/api/meta")
def meta() -> dict:
    return {
        "ok": True,
        "models": MODELS,
        "default_model": MODELS[0],
        "default_method": "auto",
        "default_max_steps": DEFAULT_MAX_STEPS,
        "methods": METHODS_META,
        "api_key_configured": bool(env_or_registry("DEEPSEEK_API_KEY")),
        "base_url": env_or_registry("DEEPSEEK_BASE_URL") or DEFAULT_BASE_URL,
        "calculator_ready": CALCULATOR is not None,
        "calculator_error": CALCULATOR_ERROR,
        "tools": [
            {
                "name": "text_similarity",
                "label": "文本相似度 / 去重",
                "protocol": "cli",
                "description": "独立 Python CLI 子进程；参数 sentence1/sentence2/method",
            },
            {
                "name": "calculate",
                "label": "算术计算器",
                "protocol": "function_calling",
                "description": "DeepSeek 原生 Function Calling；参数 expression",
            },
        ],
    }


# ============================================================================
# 3. 事件转换与任务拼接
# ============================================================================

def _event_to_payload(event: TraceEvent) -> dict:
    """把 TraceEvent 转成前端使用的 JSON 结构。"""
    detail = event.detail or {}
    base = {"step": event.step, "elapsed_s": round(float(event.elapsed_s), 4)}

    if event.kind == "model":
        return {"type": "model", **base,
                "data": {"content": str(detail.get("content", event.summary))}}

    if event.kind == "action":
        return {"type": "action", **base, "data": {
            "tool": detail.get("tool", "unknown"),
            "arguments": detail.get("arguments", {}),
            "protocol": detail.get("protocol", "cli"),
            "raw": detail.get("raw", ""),
        }}

    if event.kind == "observation":
        return {"type": "observation", **base, "data": {
            "tool": detail.get("tool", "text_similarity"),
            "result": detail.get("result", {}),
        }}

    if event.kind == "tool_call":
        return {"type": "tool_call", **base, "data": {
            "tool": detail.get("tool", "unknown"),
            "arguments": detail.get("arguments", {}),
            "result": detail.get("result", {}),
            "protocol": detail.get("protocol", "function_calling"),
            "call_id": detail.get("call_id", ""),
        }}

    if event.kind == "final":
        return {"type": "final", **base,
                "data": {"answer": str(detail.get("answer", event.summary))}}

    if event.kind == "error":
        return {"type": "error", **base, "data": {
            "message": str(detail.get("answer", event.summary)),
            "reason": detail.get("reason", ""),
        }}

    return {"type": "log", **base, "data": {"summary": event.summary}}


def _compose_task(message: str, history: list[HistoryItem]) -> str:
    """把最近几轮对话作为参考上下文拼进当前任务（agent 本身仍只跑一轮 ReAct）。"""
    usable = [item for item in history
              if (item.user or "").strip() or (item.assistant or "").strip()]
    usable = usable[-3:]
    if not usable:
        return message

    blocks: list[str] = []
    for item in usable:
        user_text = (item.user or "").strip()[:1200]
        assistant_text = (item.assistant or "").strip()[:1200]
        if user_text:
            blocks.append(f"用户：{user_text}")
        if assistant_text:
            blocks.append(f"助手：{assistant_text}")
    if not blocks:
        return message
    return (
        "【之前的对话，仅供参考，不要重复回答】\n"
        + "\n".join(blocks)
        + "\n\n【当前任务】\n"
        + message
    )


def _line(event: dict) -> str:
    return json.dumps(event, ensure_ascii=False, default=str) + "\n"


# ============================================================================
# 4. 流式聊天接口
# ============================================================================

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
    if CALCULATOR is None:
        raise HTTPException(
            status_code=500,
            detail=f"计算器工具加载失败：{CALCULATOR_ERROR}",
        )

    max_steps = max(1, min(int(req.max_steps or DEFAULT_MAX_STEPS), 20))
    method = (req.method or "auto").strip().lower().replace("-", "_")
    valid_methods = {item["method"] for item in METHODS_META}
    if method not in valid_methods:
        method = "auto"

    model = (req.model or MODEL_FALLBACK).strip() or MODEL_FALLBACK
    base_url = env_or_registry("DEEPSEEK_BASE_URL") or DEFAULT_BASE_URL
    task = _compose_task(message, req.history or [])

    def generate():
        started = time.time()
        events: queue.Queue = queue.Queue()

        yield _line({
            "type": "start",
            "data": {
                "model": model,
                "method": method,
                "max_steps": max_steps,
                "task": task,
                "base_url": base_url,
            },
        })

        def on_event(event: TraceEvent) -> None:
            try:
                events.put(_event_to_payload(event))
            except Exception:
                pass

        def run_agent() -> None:
            try:
                llm = DeepSeekClient(
                    api_key=api_key,
                    base_url=base_url,
                    model=model,
                    temperature=0.0,
                    max_tokens=1500,
                    enable_thinking=False,
                    timeout=120,
                )
                tools = ToolRuntime(
                    calculator=CALCULATOR,
                    similarity_timeout=300,
                    verbose=False,
                    api_key=api_key,
                    base_url=base_url,
                    llm_model=model,
                    forced_method=method,
                )
                agent = ReActAgent(llm=llm, tools=tools, max_steps=max_steps,
                                   verbose=False, on_event=on_event)
                result = agent.run(task)
                events.put({
                    "type": "done",
                    "data": {
                        "steps": result.steps,
                        "answer": result.answer,
                        "elapsed_s": round(time.time() - started, 2),
                    },
                })
            except AgentError as exc:
                events.put({"type": "error", "data": {"message": str(exc)}})
                events.put({"type": "done", "data": {
                    "steps": 0, "answer": "",
                    "elapsed_s": round(time.time() - started, 2),
                }})
            except Exception as exc:  # 兜底：前端永远能收到结束事件
                events.put({"type": "error", "data": {
                    "message": f"{type(exc).__name__}: {exc}",
                }})
                events.put({"type": "done", "data": {
                    "steps": 0, "answer": "",
                    "elapsed_s": round(time.time() - started, 2),
                }})

        threading.Thread(target=run_agent, daemon=True).start()

        while True:
            try:
                event = events.get(timeout=15)
            except queue.Empty:
                # 心跳：避免代理/浏览器把长时间加载模型误判为断线
                yield _line({"type": "ping",
                             "data": {"t": round(time.time() - started, 1)}})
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
# 5. 直接运行
# ============================================================================

def main() -> int:
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser(description="ReAct Agent Web 前端")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8000, type=int)
    parser.add_argument("--log-level", default="info")
    args = parser.parse_args()

    print("=" * 72)
    print("ReAct Agent Playground")
    print(f"  页面: http://{args.host}:{args.port}")
    print(f"  API : http://{args.host}:{args.port}/api/meta")
    print(f"  模型: {', '.join(MODELS)}")
    print(f"  方法: {len(METHODS_META)} 个（含 auto/all）")
    print(f"  API key: {'已配置' if env_or_registry('DEEPSEEK_API_KEY') else '未配置'}")
    print("=" * 72)
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    return 0


if __name__ == "__main__":
    sys.exit(main())
