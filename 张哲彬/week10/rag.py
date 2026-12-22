"""一个简单的 RAG 问答脚本。

完整流程：
    用户 query
      -> rerank.run_pipeline()
           -> search.search_web()       搜索网页
           -> extract.extract_main_content()  提取正文
           -> chunks.chunk_text()       文本分块
           -> rerank.rerank_chunks()    选出最相关文本块
      -> build_prompt()                 生成提示词
      -> ask_deepseek()                 调用 deepseek-flash 生成回答

运行前需要设置：
    export JINA_API_KEY="你的 Jina API Key"
    export DEEPSEEK_API_KEY="你的 DeepSeek API Key"

运行：
    python3 rag.py "苹果公司当前市值是多少"
"""

import os
import sys
from typing import Any, Dict, List, Tuple

import httpx

from rerank import run_pipeline

DEEPSEEK_URL = "https://api.deepseek.com/chat/completions"
DEFAULT_MODEL = "deepseek-flash"
DEFAULT_QUERY = "苹果公司当前市值是多少？"

SYSTEM_PROMPT = (
    "你是一个严谨的 RAG 问答助手。请只依据用户提供的检索内容回答问题；"
    "如果检索内容不足以回答，请明确说明，不要编造信息。"
)


def build_prompt(query: str, chunks: List[Dict[str, Any]]) -> str:
    """把检索到的文本块和用户问题拼成提示词。"""
    context_parts = []
    for i, item in enumerate(chunks, start=1):
        title = item.get("title") or ""
        url = item.get("url") or ""
        content = item.get("chunk") or ""

        header = f"[{i}]"
        if title:
            header += f" 标题：{title}"
        if url:
            header += f" 来源：{url}"
        context_parts.append(f"{header}\n{content}")

    context = "\n\n".join(context_parts) or "（没有检索到相关内容）"

    return f"""请根据下面的检索内容回答用户问题。
回答要求：
1. 只使用检索内容中的信息，不要编造。
2. 如果检索内容不足以回答，请直接说明。
3. 引用信息时请标注对应的编号，例如 [1]。

【检索内容】
{context}

【用户问题】
{query}
"""


def ask_deepseek(
    prompt: str,
    model: str = DEFAULT_MODEL,
    timeout: float = 120.0,
) -> str:
    """调用 DeepSeek 的 deepseek-flash 模型生成回答。"""
    api_key = os.environ.get("DEEPSEEK_API_KEY", "")
    if not api_key:
        raise RuntimeError(
            "未设置 DEEPSEEK_API_KEY 环境变量，请先执行："
            "export DEEPSEEK_API_KEY='你的 DeepSeek API Key'"
        )

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "thinking": {"type": "disabled"},
        "stream": False,
    }

    with httpx.Client(timeout=timeout) as client:
        response = client.post(DEEPSEEK_URL, headers=headers, json=payload)
        response.raise_for_status()
        data = response.json()

    message = data["choices"][0]["message"]
    return message.get("content") or ""


def rag(
    query: str,
    top_n: int = 5,
    search_num: int = 3,
    max_chars: int = 800,
    overlap_chars: int = 100,
) -> Tuple[str, str, List[Dict[str, Any]]]:
    """执行完整 RAG 流程，返回 (模型回答, 提示词, 检索到的文本块)。"""
    chunks = run_pipeline(
        query,
        search_num=search_num,
        max_chars=max_chars,
        overlap_chars=overlap_chars,
        top_n=top_n,
    )
    if not chunks:
        return "未检索到相关文本块，无法回答。", "", []

    prompt = build_prompt(query, chunks)
    answer = ask_deepseek(prompt)
    return answer, prompt, chunks


def main() -> int:
    query = " ".join(sys.argv[1:]).strip() or DEFAULT_QUERY

    try:
        answer, prompt, chunks = rag(query)
    except RuntimeError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1
    except httpx.HTTPStatusError as exc:
        print(
            f"请求失败：HTTP {exc.response.status_code} - "
            f"{exc.response.text[:500]}",
            file=sys.stderr,
        )
        return 1
    except httpx.RequestError as exc:
        print(f"网络请求失败：{exc}", file=sys.stderr)
        return 1
    except (ValueError, ImportError) as exc:
        print(f"执行失败：{exc}", file=sys.stderr)
        return 1

    print("查询：", query)
    print("\n===== 最相关的文本块 =====")
    for rank, item in enumerate(chunks, start=1):
        print(f"\n[{rank}] 相关性={item['relevance_score']:.4f}")
        if item.get("title"):
            print("标题：", item["title"])
        if item.get("url"):
            print("来源：", item["url"])
        print(item.get("chunk", ""))

    print("\n===== 注入大模型的提示词 =====")
    print(prompt)
    print("\n===== 大模型回答 =====")
    print(answer)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
