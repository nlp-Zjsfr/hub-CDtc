"""阶段 4：本地 RAG + DeepSeek 联网搜索/网页抓取 + 信源可信度分级 + 轨迹日志留痕。"""

import json
from datetime import datetime
from urllib.parse import urlparse

import requests

from config import (
    DEEPSEEK_API_KEY,
    DEEPSEEK_FETCH_URL,
    DEEPSEEK_SEARCH_URL,
    QA_LOG_FILE,
)
from rag.reranker import PolicyReranker
from rag.retriever import HybridRRFRetriever

_retriever: HybridRRFRetriever | None = None
_reranker: PolicyReranker | None = None

OFFICIAL_DOMAINS = ("gov.cn", "tjwxzj.com.cn", "tjzfbz.com.cn")
MEDIA_DOMAINS = ("enorth.com.cn", "tjyun.com", "news.cn", "people.com.cn", "xinhuanet.com")


def _get_rag_engines() -> tuple[HybridRRFRetriever, PolicyReranker]:
    global _retriever, _reranker
    if _retriever is None:
        _retriever = HybridRRFRetriever()
    if _reranker is None:
        _reranker = PolicyReranker()
    return _retriever, _reranker


def classify_source_trust(url: str) -> str:
    """联网信源可信度自动分级：官方政务 > 主流媒体 > 普通第三方。"""
    host = urlparse(url or "").netloc.lower()
    if any(host == d or host.endswith("." + d) for d in OFFICIAL_DOMAINS):
        return "HIGH_OFFICIAL"
    if any(host == d or host.endswith("." + d) for d in MEDIA_DOMAINS):
        return "MEDIUM_MEDIA"
    return "LOW_THIRD_PARTY"


def local_policy_rag(
    query: str,
    top_k: int = 4,
    only_active: bool = True,
    recall_k: int = 8,
    rrf_k: int = 60,
    use_rerank: bool = True,
) -> dict:
    """本地 RAG：状态过滤 + 双路召回 + RRF 融合 + 精排。"""
    retriever, reranker = _get_rag_engines()
    if not retriever.chunks:
        return {
            "query": query,
            "only_active": only_active,
            "error": "本地分块文件 data/chunks/chunks.json 为空，请先运行 pipeline/crawler.py 与 pipeline/chunker.py",
            "hits": [],
        }
    top_k = max(1, min(int(top_k), 12))
    recall_k = max(top_k, min(int(recall_k), 30))
    rrf_k = max(1, min(int(rrf_k), 200))
    candidates = retriever.search(
        query=query, top_k=recall_k, only_active=only_active, rrf_k=rrf_k
    )
    if use_rerank:
        reranked = reranker.rerank(query=query, candidates=candidates, top_n=top_k)
    else:
        reranked = [{**c, "rerank_score": None, "rerank_mode": "disabled"} for c in candidates[:top_k]]
    return {
        "query": query,
        "only_active": only_active,
        "params": {"top_k": top_k, "recall_k": recall_k, "rrf_k": rrf_k, "use_rerank": use_rerank},
        "recalled_count": len(candidates),
        "hit_count": len(reranked),
        "hits": reranked,
    }


def deepseek_web_search(query: str, count: int = 5, need_content: bool = False) -> dict:
    """调用 DeepSeek 官方 Search API 并自动标注信源可信度。"""
    if not DEEPSEEK_API_KEY:
        return {"query": query, "error": "未配置 DEEPSEEK_API_KEY", "results": []}
    headers = {
        "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "query": (query or "")[:128],
        "count": max(1, min(int(count), 20)),
        "need_content": bool(need_content),
    }
    try:
        resp = requests.post(DEEPSEEK_SEARCH_URL, headers=headers, json=payload, timeout=30)
        resp.raise_for_status()
        results = []
        for r in resp.json().get("results", []):
            url = r.get("url", "")
            results.append(
                {
                    "title": r.get("title"),
                    "url": url,
                    "trust_level": classify_source_trust(url),
                    "date": r.get("date"),
                    "snippet": r.get("snippet"),
                    "content": (r.get("content") or "")[:1500] if need_content else "",
                }
            )
        return {"query": query, "result_count": len(results), "results": results}
    except Exception as e:
        return {"query": query, "error": f"{type(e).__name__}: {e}", "results": []}


def deepseek_fetch_url(url: str) -> dict:
    """自选扩展工具：抓取指定网页 Markdown 正文用于核对细节。"""
    if not DEEPSEEK_API_KEY:
        return {"url": url, "error": "未配置 DEEPSEEK_API_KEY"}
    headers = {
        "Authorization": f"Bearer {DEEPSEEK_API_KEY}",
        "Content-Type": "application/json",
    }
    try:
        resp = requests.post(DEEPSEEK_FETCH_URL, headers=headers, json={"url": url}, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        return {
            "url": url,
            "trust_level": classify_source_trust(url),
            "title": data.get("title", ""),
            "content": (data.get("content") or "")[:4000],
        }
    except Exception as e:
        return {"url": url, "error": f"{type(e).__name__}: {e}"}


def append_qa_log(question: str, answer: str, tool_trace: list[dict]) -> None:
    """将每轮问答与工具调用轨迹追加写入 data/logs/qa_history.jsonl。"""
    record = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "question": question,
        "tool_trace": tool_trace,
        "answer": answer,
    }
    with QA_LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "local_policy_rag",
            "description": (
                "检索本地已分块的天津市房屋专项维修资金政策知识库。"
                "回答常规政策规定、表决比例、交存标准、公示天数、应急维修条件、办理流程时优先调用；"
                "当用户询问征求意见稿（DRAFT）或已废止旧规（EXPIRED）时可将 only_active 设为 false 核实状态。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索问题或关键词"},
                    "top_k": {"type": "integer", "description": "返回精排条数，默认 4", "default": 4},
                    "only_active": {
                        "type": "boolean",
                        "description": "是否仅查现行有效文件（status=ACTIVE），默认 true",
                        "default": True,
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "deepseek_web_search",
            "description": (
                "调用 DeepSeek 联网搜索检索天津市房屋维修资金最新政策动态、近期公告或本地知识库未覆盖的信息，"
                "返回结果自带信源可信度等级（HIGH_OFFICIAL / MEDIUM_MEDIA / LOW_THIRD_PARTY）。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "搜索词，建议包含 天津 房屋专项维修资金 等限定词",
                    },
                    "count": {"type": "integer", "description": "返回条数，默认 5", "default": 5},
                    "need_content": {
                        "type": "boolean",
                        "description": "是否同时返回正文片段，默认 false",
                        "default": False,
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "deepseek_fetch_url",
            "description": "抓取指定网页完整 Markdown 正文，用于精读官方公告、核对数字与条款细节。",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "目标网页完整 URL"},
                },
                "required": ["url"],
            },
        },
    },
]

TOOL_HANDLERS = {
    "local_policy_rag": lambda args: local_policy_rag(**args),
    "deepseek_web_search": lambda args: deepseek_web_search(**args),
    "deepseek_fetch_url": lambda args: deepseek_fetch_url(**args),
}
