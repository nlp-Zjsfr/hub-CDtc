"""Harness 工具集：本地路径入库提纲 + 本地复习 RAG 检索 + Skill 按需加载 + 产物保存。"""

import json
import re
from datetime import datetime
from pathlib import Path

from config import OUTPUTS_DIR, STUDY_LOG_FILE
from harness.skill_loader import load_skill_content
from pipeline.ingestor import OUTLINE_MD_FILE, ingest_path
from rag.reranker import StudyReranker
from rag.retriever import HybridRRFRetriever

_retriever: HybridRRFRetriever | None = None
_reranker: StudyReranker | None = None


def _get_engines() -> tuple[HybridRRFRetriever, StudyReranker]:
    global _retriever, _reranker
    if _retriever is None:
        _retriever = HybridRRFRetriever()
    if _reranker is None:
        _reranker = StudyReranker()
    return _retriever, _reranker


def tool_ingest_local_path(path: str) -> dict:
    """扫描用户指定的本地路径，完成清洗、分块、大纲提炼，并热刷新本地 RAG 索引。"""
    try:
        outline = ingest_path(path)
        retriever, _ = _get_engines()
        retriever.reload()
        return {
            "ok": True,
            "source_root": outline["source_root"],
            "doc_count": outline["doc_count"],
            "total_chars": outline["total_chars"],
            "chunk_count": outline["chunk_count"],
            "outline_preview": OUTLINE_MD_FILE.read_text(encoding="utf-8")[:3000],
        }
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


def tool_get_knowledge_outline() -> dict:
    """读取已提炼的个人复习知识大纲（data/outline.md）。"""
    if not OUTLINE_MD_FILE.exists():
        return {
            "ok": False,
            "error": "尚未生成知识大纲，请先调用 `ingest_local_path` 指定本地复习文档路径。",
        }
    return {
        "ok": True,
        "outline_file": str(OUTLINE_MD_FILE),
        "outline": OUTLINE_MD_FILE.read_text(encoding="utf-8")[:6000],
    }


def tool_search_review_notes(query: str, top_k: int = 4) -> dict:
    """从个人复习知识库中执行双路召回 + RRF 融合 + 精排，返回最相关原文片段。"""
    retriever, reranker = _get_engines()
    if not retriever.chunks:
        return {
            "ok": False,
            "error": "当前本地复习知识库为空，请先调用 `ingest_local_path` 导入本地笔记路径。",
            "hits": [],
        }
    top_k = max(1, min(int(top_k), 10))
    candidates = retriever.search(query=query, top_k=max(8, top_k * 2))
    reranked = reranker.rerank(query=query, candidates=candidates, top_n=top_k)
    return {"ok": True, "query": query, "hit_count": len(reranked), "hits": reranked}


def tool_load_skill(skill_name: str) -> dict:
    """按需加载指定 Skill 的完整 SKILL.md 规范与生成模板。"""
    return load_skill_content(skill_name)


def tool_save_study_output(filename: str, content: str) -> dict:
    """将按 Skill 生成的复习产物保存到 data/outputs/ 目录。"""
    safe_name = re.sub(r"[^a-zA-Z0-9_\u4e00-\u9fa5.-]", "_", (filename or "study_output.md").strip())
    if not safe_name.endswith(".md"):
        safe_name += ".md"
    out_path = OUTPUTS_DIR / safe_name
    out_path.write_text(content or "", encoding="utf-8")
    return {"ok": True, "saved_path": str(out_path), "chars": len(content or "")}


def append_study_log(question: str, answer: str, tool_trace: list[dict]) -> None:
    record = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "question": question,
        "tool_trace": tool_trace,
        "answer": answer,
    }
    with STUDY_LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "ingest_local_path",
            "description": "扫描用户指定的本地文件或文件夹路径，执行文本清洗、层级语义分块、重建 RAG 索引并提炼结构化知识大纲。",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "本地复习文档文件夹或单文件的绝对/相对路径"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_knowledge_outline",
            "description": "读取当前已提炼好的个人复习知识大纲（包含所有文档标题、章节结构与要点摘要）。生成复习内容前应先查看大纲把握全局。",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_review_notes",
            "description": "基于双路召回 + RRF 融合 + 精排检索个人复习笔记原文，获取具体公式、定义、原理与细节证据。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索知识点或关键词"},
                    "top_k": {"type": "integer", "description": "返回精排片段条数，默认 4", "default": 4},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "load_skill",
            "description": "按需读取指定 Skill 的完整 SKILL.md 指令、步骤与输出格式模板。当任务匹配某个可用 Skill 时必须先调用本工具。",
            "parameters": {
                "type": "object",
                "properties": {
                    "skill_name": {"type": "string", "description": "可用 Skill 列表中的技能名称"},
                },
                "required": ["skill_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_study_output",
            "description": "当用户要求把生成的复习提纲、题库、闪卡或报告保存为文件时调用，落盘到 data/outputs/。",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string", "description": "输出文件名，例如 rag_quiz.md"},
                    "content": {"type": "string", "description": "完整的 Markdown 输出内容"},
                },
                "required": ["filename", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "delegate_to_subagent",
            "description": (
                "把子任务委派给独立的专业 Subagent 在隔离上下文中执行，并收回精炼结果。"
                "可选 agent_name：research_subagent（多轮深度检索与跨文档对比）、"
                "quiz_subagent（基于原文设计带答案和出处的自测题）、"
                "reviewer_subagent（事实核验、引用检查与查漏补缺）。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "agent_name": {
                        "type": "string",
                        "enum": ["research_subagent", "quiz_subagent", "reviewer_subagent"],
                        "description": "要委派的 Subagent 名称",
                    },
                    "task": {
                        "type": "string",
                        "description": "清晰、自包含的子任务说明（Subagent 看不到主对话历史，请把关键主题和要求写完整）",
                    },
                    "context_hint": {
                        "type": "string",
                        "description": "可选：需要传递给 Subagent 的背景信息或待审校草稿",
                    },
                },
                "required": ["agent_name", "task"],
            },
        },
    },
]

TOOL_HANDLERS = {
    "ingest_local_path": lambda args: tool_ingest_local_path(**args),
    "get_knowledge_outline": lambda args: tool_get_knowledge_outline(),
    "search_review_notes": lambda args: tool_search_review_notes(**args),
    "load_skill": lambda args: tool_load_skill(**args),
    "save_study_output": lambda args: tool_save_study_output(**args),
}
