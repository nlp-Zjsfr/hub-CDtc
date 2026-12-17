"""使用 Qwen Reranker 从文本块中选出与查询最相关的若干块。

核心函数：
    rerank_chunks(query, chunks, top_n=5, model=..., api_key=...)

主流程示例会依次调用工作区中的：
    search.py   -> 搜索网页
    extract.py  -> 提取网页正文（可选，失败时使用搜索结果自带正文）
    chunks.py   -> 文本分块
    rerank.py   -> 对文本块重排序并输出 Top N

运行方式：
    export JINA_API_KEY="你的_Jina_API_Key"
    export DASHSCOPE_API_KEY="你的_DashScope_API_Key"
    export DASHSCOPE_BASE_URL="https://<WorkspaceId>.cn-beijing.maas.aliyuncs.com/compatible-api/v1"
    python3 rerank.py "苹果公司当前市值是多少" --top-n 3
"""

import argparse
import os
import sys
from typing import Any, Dict, List, Optional

import httpx

DEFAULT_MODEL = "qwen3.7-text-rerank"
DEFAULT_QUERY = "What is the market cap of Apple today?"


def rerank_chunks(
    query: str,
    chunks: List[str],
    top_n: int = 5,
    model: str = DEFAULT_MODEL,
    timeout: float = 60.0,
    api_key: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """对文本块进行重排序，返回相关性最高的 top_n 个文本块。

    参数：
        query: 用户查询语句
        chunks: 已经分好的全部文本块
        top_n: 返回最相关的文本块数量
        model: Qwen reranker 模型名称
        timeout: 请求超时时间（秒）
        api_key: DashScope API Key；不传时读取环境变量 DASHSCOPE_API_KEY

    返回：
        字典列表，每项格式：
        {
            "index": 文本块在原始 chunks 列表中的下标,
            "chunk": 文本块内容,
            "relevance_score": 相关性分数
        }
        结果按 relevance_score 从高到低排序。
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query 不能为空")
    if top_n <= 0:
        raise ValueError("top_n 必须大于 0")

    chunk_list = list(chunks)
    # 过滤空块，同时记录它们在原始列表中的下标，保证返回的 index 仍可定位。
    valid_indices = [
        index
        for index, chunk in enumerate(chunk_list)
        if isinstance(chunk, str) and chunk.strip()
    ]
    if not valid_indices:
        return []

    api_key = (
        api_key
        if api_key is not None
        else os.environ.get("DASHSCOPE_API_KEY", "")
    )
    if not api_key:
        raise RuntimeError(
            "未设置 DASHSCOPE_API_KEY 环境变量，请先执行："
            "export DASHSCOPE_API_KEY='你的 DashScope API Key'"
        )

    base_url = os.environ.get("DASHSCOPE_BASE_URL", "").rstrip("/")
    if not base_url:
        raise RuntimeError(
            "未设置 DASHSCOPE_BASE_URL 环境变量，请设置为包含 WorkspaceId 的 "
            "DashScope compatible-api/v1 地址"
        )

    documents = [chunk_list[index] for index in valid_indices]
    request_top_n = min(top_n, len(documents))

    payload = {
        "model": model,
        "query": query,
        "documents": documents,
        "top_n": request_top_n,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }

    with httpx.Client(timeout=timeout) as client:
        response = client.post(
            f"{base_url}/reranks",
            headers=headers,
            json=payload,
        )
        response.raise_for_status()
        data = response.json()

    raw_results = data.get("results")
    if not isinstance(raw_results, list):
        raise ValueError(
            f"Reranker 响应格式异常：{str(data)[:500]}"
        )

    ranked: List[Dict[str, Any]] = []
    for item in raw_results:
        if not isinstance(item, dict):
            continue

        local_index = item.get("index")
        if (
            not isinstance(local_index, int)
            or local_index < 0
            or local_index >= len(valid_indices)
        ):
            continue

        original_index = valid_indices[local_index]
        score = item.get("relevance_score", 0.0)
        try:
            score = float(score)
        except (TypeError, ValueError):
            score = 0.0

        # 优先使用原始文本块，避免接口返回内容被截断或改写。
        chunk_text = chunk_list[original_index]
        document = item.get("document")
        if not chunk_text:
            if isinstance(document, dict):
                chunk_text = document.get("text") or ""
            elif isinstance(document, str):
                chunk_text = document

        ranked.append(
            {
                "index": original_index,
                "chunk": chunk_text,
                "relevance_score": score,
            }
        )

    ranked.sort(key=lambda item: item["relevance_score"], reverse=True)
    return ranked[:request_top_n]


def run_pipeline(
    query: str,
    search_num: int = 3,
    max_chars: int = 800,
    overlap_chars: int = 100,
    top_n: int = 5,
    model: str = DEFAULT_MODEL,
    use_extract: bool = True,
    timeout: float = 60.0,
) -> List[Dict[str, Any]]:
    """完整测试流程：搜索 -> 提取正文 -> 分块 -> 重排序。"""
    # 延迟导入，避免只使用 rerank_chunks 时必须安装搜索/提取相关依赖。
    from chunks import chunk_text
    from search import search_web

    search_results = search_web(
        query,
        num=search_num,
        timeout=timeout,
    )

    extract_fn = None
    if use_extract:
        try:
            from extract import extract_main_content

            extract_fn = extract_main_content
        except Exception as exc:
            print(
                f"extract.py 导入失败，将直接使用搜索结果中的正文：{exc}",
                file=sys.stderr,
            )

    all_chunks: List[str] = []
    sources: List[Dict[str, str]] = []

    for result in search_results:
        url = result.get("url") or ""
        title = result.get("title") or ""
        content = result.get("content") or ""

        if extract_fn is not None and url:
            try:
                extracted = extract_fn(url)
                if extracted and extracted.strip():
                    content = extracted
            except Exception as exc:
                print(
                    f"正文提取失败，改用搜索结果正文：{url}（{exc}）",
                    file=sys.stderr,
                )

        if not content.strip():
            continue

        for part in chunk_text(
            content,
            max_chars=max_chars,
            overlap_chars=overlap_chars,
        ):
            all_chunks.append(part)
            sources.append({"url": url, "title": title})

    if not all_chunks:
        return []

    ranked = rerank_chunks(
        query,
        all_chunks,
        top_n=top_n,
        model=model,
        timeout=timeout,
    )

    # 把来源信息补充到返回结果中，方便定位原文。
    for item in ranked:
        index = item.get("index")
        if isinstance(index, int) and 0 <= index < len(sources):
            item["url"] = sources[index]["url"]
            item["title"] = sources[index]["title"]

    return ranked


def main() -> int:
    parser = argparse.ArgumentParser(
        description="搜索网页、文本分块，并使用 Qwen Reranker 输出最相关的文本块。"
    )
    parser.add_argument(
        "query",
        nargs="*",
        help=f"查询语句；不提供时使用默认查询：{DEFAULT_QUERY}",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=5,
        help="输出最相关文本块的数量（默认 5）",
    )
    parser.add_argument(
        "--search-num",
        type=int,
        default=3,
        help="搜索网页数量（默认 3）",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=800,
        help="每个文本块的最大字符数（默认 800）",
    )
    parser.add_argument(
        "--overlap-chars",
        type=int,
        default=100,
        help="相邻文本块的重叠字符数（默认 100）",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Reranker 模型名称（默认 {DEFAULT_MODEL}）",
    )
    parser.add_argument(
        "--no-extract",
        action="store_true",
        help="不调用 extract.py 提取正文，直接使用搜索结果中的正文",
    )
    args = parser.parse_args()

    query = " ".join(args.query).strip() or DEFAULT_QUERY

    try:
        results = run_pipeline(
            query,
            search_num=args.search_num,
            max_chars=args.max_chars,
            overlap_chars=args.overlap_chars,
            top_n=args.top_n,
            model=args.model,
            use_extract=not args.no_extract,
        )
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

    if not results:
        print("没有找到可用的文本块。", file=sys.stderr)
        return 1

    print(f"查询：{query}\n")
    for rank, item in enumerate(results, start=1):
        print(f"===== Top {rank} =====")
        print(f"原始文本块编号：{item['index']}")
        print(f"相关性分数：{item['relevance_score']:.4f}")
        if item.get("title"):
            print(f"标题：{item['title']}")
        if item.get("url"):
            print(f"来源：{item['url']}")
        print("文本块内容：")
        print(item["chunk"])
        print("-" * 80)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
