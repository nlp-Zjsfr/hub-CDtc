import argparse
import json
import os
import sys
from typing import Optional
from urllib.parse import quote

import httpx

SEARCH_URL = "https://s.jina.ai/"
DEFAULT_QUERY = "What is the market cap of Apple today?"


def search_web(
    query: str,
    num: int = 5,
    timeout: float = 60.0,
    api_key: Optional[str] = None,
) -> list:
    """调用 Jina Search API 搜索网页，返回标题、链接和正文内容。

    返回值为字典列表，每个字典包含：
    - title: 网页标题
    - url: 网页链接
    - description: 搜索摘要
    - content: 网页正文（Markdown 文本）
    """
    api_key = api_key if api_key is not None else os.environ.get("JINA_API_KEY", "")
    if not api_key:
        raise RuntimeError(
            "未设置 JINA_API_KEY 环境变量，请先执行："
            "export JINA_API_KEY='你的 Jina API Key'"
        )

    # Jina Search API 的查询词放在 URL 路径中，参数通过 query string 传递。
    url = f"{SEARCH_URL}{quote(query, safe='')}"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Accept": "application/json",
    }
    params = {
        "base": "initial",
        "respondWith": "content",  # 返回每个结果页面的正文内容
        "retainImages": "all",
        "retainMedia": "link",
        "retainLinks": "all",
        "type": "web",
        "num": num,
    }

    with httpx.Client(timeout=timeout) as client:
        resp = client.get(url, headers=headers, params=params)
        resp.raise_for_status()
        payload = resp.json()

    # Jina Search API 的正常返回结构为：
    # {"code": 200, "status": 20000, "data": [{"title": ..., "url": ...,
    #  "description": ..., "content": ...}]}
    # 这里同时兼容旧版 message.data 结构。
    results = payload.get("data")
    if results is None and isinstance(payload.get("message"), dict):
        results = payload["message"].get("data")
    if not isinstance(results, list):
        results = []

    normalized = []
    for item in results:
        if not isinstance(item, dict):
            continue
        normalized.append(
            {
                "title": item.get("title") or "",
                "url": item.get("url") or item.get("finalUrl") or "",
                "description": item.get("description") or "",
                "content": item.get("content") or item.get("text") or "",
            }
        )
    return normalized


def main() -> int:
    parser = argparse.ArgumentParser(
        description="使用 Jina Search API 搜索网页，并输出网页链接和内容。"
    )
    parser.add_argument(
        "query",
        nargs="*",
        help=f"搜索关键词；不提供时使用默认查询：{DEFAULT_QUERY}",
    )
    parser.add_argument(
        "--num",
        type=int,
        default=5,
        help="返回结果数量（0-20，默认 5）",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="以 JSON 格式输出完整结果",
    )
    args = parser.parse_args()

    query = " ".join(args.query).strip() or DEFAULT_QUERY

    try:
        results = search_web(query, num=args.num)
    except RuntimeError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1
    except httpx.HTTPStatusError as exc:
        print(
            f"请求失败：HTTP {exc.response.status_code} - {exc.response.text[:500]}",
            file=sys.stderr,
        )
        return 1
    except httpx.RequestError as exc:
        print(f"网络请求失败：{exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"响应解析失败：{exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return 0

    print(f"查询：{query}")
    print(f"共找到 {len(results)} 条结果\n")
    for index, item in enumerate(results, 1):
        print(f"[{index}] {item['title'] or '(无标题)'}")
        print(f"链接：{item['url'] or '(未知)'}")
        if item["description"]:
            print(f"摘要：{item['description']}")
        # print("内容：")
        # print(item["content"] or "(无内容)")
        print("-" * 80)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
