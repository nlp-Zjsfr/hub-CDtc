#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Week12 主 Agent + subagent 工具网页后端。

启动（默认 8011，避开 week10 的 8010）：
    cd D:\\deeplearning\\week12\\homework
    python agent\\web_app.py
    # 打开 http://127.0.0.1:8011

也可以：
    python -m uvicorn agent.web_app:app --host 127.0.0.1 --port 8011

接口：
    GET  /api/meta    模型、默认值、工具列表、知识库概况、API key 状态
    GET  /api/health  健康检查
    POST /api/chat    请求体 {message, model, max_steps, top_k, auto_top_k, max_subagents, history}
                      返回 NDJSON 流：start / retrieval / model /
                      tool_start / tool_result / final / error / done / ping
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
ROOT_DIR = AGENT_DIR.parent
if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from rag.config import (  # noqa: E402
    DATA_DIR,
    DEFAULT_BASE_URL,
    DEFAULT_INDEX_PATH,
    env_or_registry,
)
from react_agent import (  # noqa: E402
    DEFAULT_AUTO_TOP_K,
    DEFAULT_MAX_SUBAGENTS,
    DEFAULT_MAX_STEPS,
    DEFAULT_MODEL,
    DEFAULT_SUBAGENT_MAX_STEPS,
    DEFAULT_TOP_K,
    DeepSeekClient,
    MAX_SUBAGENTS_LIMIT,
    build_main_agent,
    load_knowledge_tool,
)

WEB_DIR = AGENT_DIR / "web"
SLIDES_DIR = DATA_DIR / "slides"
DEFAULT_PORT = 8011
MAX_STEPS_LIMIT = 16
MAX_TOP_K_LIMIT = 10
MAX_AUTO_TOP_K_LIMIT = 10

EXAMPLES = [
    "这份课件主要讲了什么？",
    "窗口越大，记住的信息就一定越多吗？",
    "什么是认知漂移？",
    "为什么同一问题两次回答会不一样？",
    "有损压缩的代价是什么？",
    "KV cache 为什么能复用？图中第 2 轮命中了多少 token？",
    "渐进式披露是什么？它和全量注入有什么区别？",
    "怎么判断该用无损压缩还是有损压缩？",
    "评价一个记忆系统只看哪三件事？",
    "长期记忆存在哪里？Markdown 和 SQLite 冲突时以谁为准？",
    "自动触发压缩有哪五种？",
    "句柄三要素是什么？取回失败怎么办？",
]

SUBAGENT_EXAMPLE = (
    "请在第一轮并行发出三个 subagent 工具调用（同一条 assistant 消息，不要分三轮），"
    "用三个子agent分别解析下面三个 PPTX，每个文件一个子agent："
    "D:\\deeplearning\\week12\\week12-开源Harness对比\\week12_开源Harness对比.pptx；"
    "D:\\deeplearning\\week9\\第九周 Agent与工具\\week9-Agent与工具\\week9-Agent与工具\\week9_Agent与工具.pptx；"
    "D:\\deeplearning\\week8\\week8-文本匹配\\week8-文本匹配\\week8_去重与相似.pptx。"
    "每个子agent返回标题、页数、章节结构和带页码的核心内容摘要；"
    "然后你自己也用 parse_pptx 解析这三个文件并对比结果。"
    "不要使用外部知识，也不要调用 search_knowledge。"
)

try:
    TOOL_MODULE = load_knowledge_tool()
    TOOL_ERROR = ""
except Exception as exc:  # 启动时把错误留给 /api/meta 和前端提示
    TOOL_MODULE = None
    TOOL_ERROR = f"{type(exc).__name__}: {exc}"


def _warmup_biencoder() -> None:
    """后台预热本地向量模型；失败不影响 BM25 服务启动。"""
    try:
        if TOOL_MODULE is not None:
            TOOL_MODULE.warmup_biencoder(DEFAULT_INDEX_PATH)
    except Exception as exc:
        print(f"[biencoder warmup] {type(exc).__name__}: {exc}", file=sys.stderr)


if TOOL_MODULE is not None:
    threading.Thread(
        target=_warmup_biencoder,
        name="biencoder-warmup",
        daemon=True,
    ).start()

MODEL_FLASH = env_or_registry("DEEPSEEK_MODEL_FLASH") or DEFAULT_MODEL
MODEL_PRO = env_or_registry("DEEPSEEK_MODEL_PRO")
MODELS = [MODEL_FLASH]
if MODEL_PRO and MODEL_PRO != MODEL_FLASH:
    MODELS.append(MODEL_PRO)


# ============================================================================
# 1. FastAPI 应用与静态文件
# ============================================================================
app = FastAPI(title="Week11 RAG 课件问答", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")
else:
    raise RuntimeError(f"找不到前端目录：{WEB_DIR}")

SLIDES_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/media/slides", StaticFiles(directory=str(SLIDES_DIR)), name="slides")


class HistoryItem(BaseModel):
    user: str = ""
    assistant: str = ""


class ChatRequest(BaseModel):
    message: str
    model: str | None = None
    max_steps: int = DEFAULT_MAX_STEPS
    top_k: int = DEFAULT_TOP_K
    auto_top_k: int = DEFAULT_AUTO_TOP_K
    max_subagents: int = DEFAULT_MAX_SUBAGENTS
    history: list[HistoryItem] = Field(default_factory=list)


def _kb_info() -> dict:
    if TOOL_MODULE is None:
        return {}
    try:
        return TOOL_MODULE.get_meta(DEFAULT_INDEX_PATH)
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}


@app.get("/")
def index() -> FileResponse:
    page = WEB_DIR / "index.html"
    if not page.exists():
        raise HTTPException(status_code=500, detail="web/index.html 不存在")
    return FileResponse(page)


@app.get("/api/health")
def health() -> dict:
    kb = _kb_info()
    return {
        "ok": True,
        "tool_ready": TOOL_MODULE is not None,
        "tool_error": TOOL_ERROR,
        "kb_ready": bool(kb.get("ok")),
        "slides": kb.get("slides") or kb.get("slide_count") or 0,
        "biencoder_ready": bool(kb.get("biencoder_ready")),
        "biencoder_loaded": bool(kb.get("biencoder_loaded")),
        "embedding_model": kb.get("embedding_model", ""),
        "api_key_configured": bool(env_or_registry("DEEPSEEK_API_KEY")),
        "time": time.time(),
    }


@app.get("/api/meta")
def meta() -> dict:
    kb = _kb_info()
    return {
        "ok": True,
        "app": "week12-subagent-agent",
        "title": "Week12 主Agent · RAG + 子agent",
        "models": MODELS,
        "default_model": MODELS[0],
        "default_max_steps": DEFAULT_MAX_STEPS,
        "default_top_k": DEFAULT_TOP_K,
        "default_auto_top_k": DEFAULT_AUTO_TOP_K,
        "default_max_subagents": DEFAULT_MAX_SUBAGENTS,
        "default_subagent_max_steps": DEFAULT_SUBAGENT_MAX_STEPS,
        "limits": {
            "max_steps": MAX_STEPS_LIMIT,
            "top_k": MAX_TOP_K_LIMIT,
            "auto_top_k": MAX_AUTO_TOP_K_LIMIT,
            "max_subagents": MAX_SUBAGENTS_LIMIT,
        },
        "api_key_configured": bool(env_or_registry("DEEPSEEK_API_KEY")),
        "base_url": env_or_registry("DEEPSEEK_BASE_URL") or DEFAULT_BASE_URL,
        "tool_ready": TOOL_MODULE is not None,
        "tool_error": TOOL_ERROR,
        "tool": {
            "name": "search_knowledge",
            "label": "检索本地课件知识库",
            "modes": ["search", "slide", "outline"],
            "description": (
                "主知识库检索：BM25 + BiEncoder（Qwen3-Embedding）两路各召回 top10，"
                "RRF 融合后返回相关页、直接读某一页或查看完整目录。"
                "返回文字、表格、讲者备注与画面说明，并带页码。"
            ),
        },
        "tools": [
            {
                "name": "search_knowledge",
                "label": "检索主知识库",
                "description": "BM25 + BiEncoder 两路各 top10，RRF 融合；支持 search/slide/outline。",
            },
            {
                "name": "parse_pptx",
                "label": "解析任意 PPTX",
                "description": "返回标题、页数、目录以及每页文字/表格/讲者备注；mode=full|outline。",
            },
            {
                "name": "subagent",
                "label": "派生子agent",
                "description": (
                    f"主agent最多调用 {MAX_SUBAGENTS_LIMIT} 次；子agent只有 parse_pptx，"
                    "不能继续派生，只返回最终结论和用量；同一轮多个调用会并行执行。"
                ),
            },
        ],
        "retrieval": {
            "mode": "bm25+biencoder",
            "recall_per_route": 10,
            "fusion": "rrf_k60",
            "embedding_model": "Qwen3-Embedding-0.6B",
            "embedding_model_path": (
                kb.get("biencoder", {}).get("model_path")
                if isinstance(kb.get("biencoder"), dict)
                else ""
            ),
        },
        "kb": kb,
        "index_path": str(DEFAULT_INDEX_PATH),
        "examples": EXAMPLES,
        "subagent": {
            "max_children": MAX_SUBAGENTS_LIMIT,
            "parallel": True,
            "max_parallel": MAX_SUBAGENTS_LIMIT,
            "child_tools": ["parse_pptx"],
            "child_can_spawn": False,
            "default_child_max_steps": DEFAULT_SUBAGENT_MAX_STEPS,
            "example": SUBAGENT_EXAMPLE,
        },
        "stream": "NDJSON",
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
        raise HTTPException(status_code=500, detail=f"知识库工具加载失败：{TOOL_ERROR}")
    kb = _kb_info()
    if not kb.get("ok"):
        raise HTTPException(
            status_code=500,
            detail=f"知识库索引不可用：{kb.get('error') or '请先运行 python rag/ingest.py'}",
        )

    max_steps = _clamp(req.max_steps, 1, MAX_STEPS_LIMIT, DEFAULT_MAX_STEPS)
    top_k = _clamp(req.top_k, 1, MAX_TOP_K_LIMIT, DEFAULT_TOP_K)
    auto_top_k = _clamp(req.auto_top_k, 0, MAX_AUTO_TOP_K_LIMIT, DEFAULT_AUTO_TOP_K)
    max_subagents = _clamp(
        req.max_subagents, 0, MAX_SUBAGENTS_LIMIT, DEFAULT_MAX_SUBAGENTS
    )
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
                    max_tokens=12000,
                    enable_thinking=False,
                    timeout=120,
                )
                agent = build_main_agent(
                    llm=llm,
                    knowledge_module=TOOL_MODULE,
                    index_path=DEFAULT_INDEX_PATH,
                    default_top_k=top_k,
                    max_steps=max_steps,
                    auto_retrieve=auto_top_k > 0,
                    auto_top_k=auto_top_k,
                    max_subagents=max_subagents,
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
                        "retrieval_count": len(result.auto_retrieval.get("results") or []),
                        "max_subagents": max_subagents,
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

    parser = argparse.ArgumentParser(description="Week12 主 Agent + subagent 网页")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=DEFAULT_PORT, type=int)
    parser.add_argument("--log-level", default="info")
    args = parser.parse_args()

    kb = _kb_info()
    print("=" * 72)
    print("Week12 主 Agent + subagent 网页")
    print(f"  页面: http://{args.host}:{args.port}")
    print(f"  API : http://{args.host}:{args.port}/api/meta")
    print(f"  模型: {', '.join(MODELS)}")
    print("  工具: search_knowledge + parse_pptx + subagent（最多3个并行子agent）")
    if kb.get("ok"):
        print(
            f"  知识库: {kb.get('title')} · {kb.get('slides')} 页 · "
            f"{kb.get('caption_count')} 条画面说明 · 索引于 {kb.get('indexed_at')}"
        )
        if kb.get("biencoder_ready"):
            print(
                f"  向量: {kb.get('embedding_model')} · "
                f"{kb.get('embedding_dimension')}d · "
                "BM25 + BiEncoder 各 top10 → RRF"
            )
        else:
            print(f"  BiEncoder 未就绪: {kb.get('biencoder_error')}")
    else:
        print(f"  知识库不可用: {kb.get('error') or TOOL_ERROR or '请先运行 rag/ingest.py'}")
    print(f"  API key: {'已配置' if env_or_registry('DEEPSEEK_API_KEY') else '未配置'}")
    print(f"  工具加载: {'正常' if TOOL_MODULE is not None else TOOL_ERROR}")
    print("=" * 72)
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    return 0


if __name__ == "__main__":
    sys.exit(main())
