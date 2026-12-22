#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
web_search.py —— 唯一的在线信息获取工具
================================================

这个工具封装了 DeepSeek 的两个官方网页 API：

  Search: POST https://api.deepseek.com/v1/tools/search
  Fetch : POST https://api.deepseek.com/v1/tools/fetch

对 agent 只暴露一个 Function Calling 函数 ``web_search``：

  * 传 query  → 调 Search API 得到结构化结果（标题/URL/摘要/时间/相关性），
                再对排名前 fetch_top 条结果调 Fetch API 拿 Markdown 全文；
  * 传 url    → 直接调 Fetch API 读取指定页面；
  * 两者都传  → 直接读取 url（需要搜索就再调用一次）。

返回结构（成功）示例::

    {
      "ok": true,
      "tool": "web_search",
      "mode": "search",
      "query": "DeepSeek V4.1 Flash release",
      "query_truncated": false,
      "results": [
        {
          "title": "...",
          "url": "https://...",
          "snippet": "...",
          "summary": "...",
          "date": "2026-12-13T16:00:00+00:00",
          "site_name": "DeepSeek API Docs",
          "rerank_score": 2.66,
          "authority": 3,
          "fetch_ok": true,
          "content": "# ...",
          "content_truncated": false
        }
      ],
      "fetch_top": 1,
      "fetched": 1,
      "elapsed_ms": 3200.0
    }

设计要点：
  * 一个函数同时覆盖搜索和抓取，agent 只有一个工具；
  * query 自动截断到 API 规定的 128 字符，避免 400；
  * count 限制 1~50，fetch_top 限制 0~5，单页正文限制字符数；
  * 408/429/5xx 自动重试（官方建议），其他 4xx 不重试；
  * 失败也返回结构化 JSON，绝不抛异常给 agent；
  * 网页内容只作为资料返回，不执行网页里的任何指令。

环境变量：
  DEEPSEEK_API_KEY          必填
  DEEPSEEK_BASE_URL         可选，默认 https://api.deepseek.com
  DEEPSEEK_TOOLS_BASE_URL   可选，单独指定 Search/Fetch 的 base URL

命令行（便于单独验证）：
  python web_search.py --query "DeepSeek V4.1 Flash release" --count 3 --fetch-top 1
  python web_search.py --url "https://api-docs.deepseek.com/" --json
  python web_search.py --self-test
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import requests

DEFAULT_TOOLS_BASE = "https://api.deepseek.com"
SEARCH_PATH = "/v1/tools/search"
FETCH_PATH = "/v1/tools/fetch"

DEFAULT_COUNT = 5
DEFAULT_FETCH_TOP = 1
DEFAULT_MAX_CHARS = 6000
MAX_QUERY_CHARS = 128
MAX_URL_CHARS = 8192
REQUEST_TIMEOUT = 60
MAX_RETRIES = 3
RETRY_STATUS = {408, 429, 500, 502, 503, 504}

# ============================================================================
# 1. 给大模型看的 Function Calling schema（唯一工具）
# ============================================================================

WEB_SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": (
            "在线搜索并读取网页。内部使用 DeepSeek Search API 搜索、"
            "DeepSeek Fetch API 抓取网页 Markdown 全文。"
            "传 query 表示搜索并对排名靠前的结果抓取全文；"
            "传 url 表示直接读取指定页面；两者都传时直接读取 url。"
            "返回标题、URL、摘要、发布时间、相关性分数和网页正文。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "搜索词，1~128 字符，支持 site:、引号、after:/before: 等语法。"
                        "支持英文/中文。需要最新信息时在 query 里写清主题和时间范围。"
                    ),
                },
                "url": {
                    "type": "string",
                    "description": (
                        "可选。要直接读取的网页 URL（http/https）。"
                        "用户给出链接时用这个参数；不传则按 query 搜索。"
                    ),
                },
                "count": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 50,
                    "description": "搜索结果数量，默认 5。",
                },
                "fetch_top": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 5,
                    "description": (
                        "对前 N 条搜索结果抓取全文，默认 1。"
                        "只想看摘要时传 0；需要深入阅读时传 2~3。"
                    ),
                },
                "max_chars": {
                    "type": "integer",
                    "minimum": 500,
                    "maximum": 20000,
                    "description": "每个网页正文最多返回的字符数，默认 6000。",
                },
            },
            "additionalProperties": False,
        },
    },
}


# ============================================================================
# 2. 配置与 HTTP
# ============================================================================

def env_or_registry(name: str) -> str:
    """先读环境变量；Windows 下回退到用户级环境变量（终端未继承新变量时有用）。"""
    value = os.environ.get(name, "").strip()
    if value or os.name != "nt":
        return value
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
            return str(winreg.QueryValueEx(key, name)[0]).strip()
    except (OSError, ImportError):
        return ""


def _tools_base() -> str:
    base = (env_or_registry("DEEPSEEK_TOOLS_BASE_URL")
            or env_or_registry("DEEPSEEK_BASE_URL")
            or DEFAULT_TOOLS_BASE)
    return base.rstrip("/")


def _api_key() -> str:
    return env_or_registry("DEEPSEEK_API_KEY")


def _as_int(value, default: int, low: int, high: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        number = default
    return max(low, min(high, number))


def _post_json(path: str, payload: dict) -> tuple[dict | None, int, str]:
    """
    调用 DeepSeek 工具 API。返回 (json, http_status, error_message)。
    对 408/429/5xx 和网络异常做有限重试。
    """
    key = _api_key()
    if not key:
        return None, 0, "未配置 DEEPSEEK_API_KEY"

    url = _tools_base() + path
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }
    last_error = ""
    for attempt in range(MAX_RETRIES):
        try:
            response = requests.post(
                url, headers=headers, json=payload, timeout=REQUEST_TIMEOUT)
        except requests.RequestException as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < MAX_RETRIES - 1:
                time.sleep(1.5 * (attempt + 1))
                continue
            return None, 0, last_error

        if response.status_code == 200:
            try:
                data = response.json()
                if isinstance(data, dict):
                    return data, 200, ""
                return None, 200, "响应不是 JSON 对象"
            except ValueError:
                return None, 200, "响应不是合法 JSON"

        message = ""
        try:
            error = response.json().get("error", {})
            message = error.get("message") or json.dumps(error, ensure_ascii=False)
        except Exception:
            message = response.text[:300]
        message = f"HTTP {response.status_code}: {message}"

        if response.status_code in RETRY_STATUS and attempt < MAX_RETRIES - 1:
            last_error = message
            time.sleep(1.5 * (attempt + 1))
            continue
        return None, response.status_code, message

    return None, 0, last_error or "请求失败"


# ============================================================================
# 3. Search / Fetch 两个底层动作
# ============================================================================

def _elapsed_ms(started: float) -> float:
    return round((time.time() - started) * 1000, 1)


def search_web(query: str, count: int = DEFAULT_COUNT,
               ori_question: str = "", need_content: bool = False) -> dict:
    """调用 Search API，返回归一化后的结果列表（不含 Fetch 全文）。"""
    started = time.time()
    query = " ".join(str(query or "").split())
    if not query:
        return {"ok": False, "tool": "web_search", "mode": "search",
                "error": "query 不能为空"}

    truncated = len(query) > MAX_QUERY_CHARS
    query = query[:MAX_QUERY_CHARS]

    payload = {
        "query": query,
        "count": _as_int(count, DEFAULT_COUNT, 1, 50),
        "need_content": bool(need_content),
    }
    if ori_question:
        original = " ".join(str(ori_question).split())[:MAX_QUERY_CHARS]
        if original:
            payload["ori_question"] = original

    data, status, error = _post_json(SEARCH_PATH, payload)
    if data is None:
        return {
            "ok": False, "tool": "web_search", "mode": "search",
            "query": query, "status": status, "error": error,
            "elapsed_ms": _elapsed_ms(started),
        }

    results = []
    for item in data.get("results", []) or []:
        results.append({
            "title": item.get("title", "") or "",
            "url": item.get("url", "") or "",
            "snippet": item.get("snippet", "") or "",
            "summary": item.get("summary", "") or "",
            "date": item.get("date"),
            "site_name": item.get("site_name"),
            "rerank_score": item.get("rerank_score"),
            "authority": item.get("authority"),
        })

    return {
        "ok": True,
        "tool": "web_search",
        "mode": "search",
        "query": query,
        "query_truncated": truncated,
        "count": len(results),
        "results": results,
        "api": "deepseek-search",
        "elapsed_ms": _elapsed_ms(started),
    }


def fetch_page(url: str, max_chars: int = DEFAULT_MAX_CHARS) -> dict:
    """调用 Fetch API，读取单个 URL 的标题与 Markdown 正文。"""
    started = time.time()
    url = str(url or "").strip()
    if not url:
        return {"ok": False, "tool": "web_search", "mode": "fetch",
                "error": "url 不能为空"}
    if len(url) > MAX_URL_CHARS:
        return {"ok": False, "tool": "web_search", "mode": "fetch",
                "url": url[:200] + "…", "error": f"URL 超过 {MAX_URL_CHARS} 字符"}
    if not (url.startswith("http://") or url.startswith("https://")):
        return {"ok": False, "tool": "web_search", "mode": "fetch",
                "url": url, "error": "URL 必须是 http:// 或 https://"}

    data, status, error = _post_json(FETCH_PATH, {"url": url})
    if data is None:
        return {
            "ok": False, "tool": "web_search", "mode": "fetch",
            "url": url, "status": status, "error": error,
            "elapsed_ms": _elapsed_ms(started),
        }

    content = data.get("content", "") or ""
    limit = _as_int(max_chars, DEFAULT_MAX_CHARS, 500, 20000)
    truncated = len(content) > limit
    if truncated:
        content = content[:limit] + "\n…（内容已截断）"

    return {
        "ok": True,
        "tool": "web_search",
        "mode": "fetch",
        "url": url,
        "title": data.get("title", "") or "",
        "content": content,
        "content_chars": len(content),
        "content_truncated": truncated,
        "api": "deepseek-fetch",
        "elapsed_ms": _elapsed_ms(started),
    }


# ============================================================================
# 4. 对 agent 暴露的唯一入口
# ============================================================================

def web_search(query: str = "", url: str = "", count: int = DEFAULT_COUNT,
               fetch_top: int = DEFAULT_FETCH_TOP,
               max_chars: int = DEFAULT_MAX_CHARS,
               ori_question: str = "") -> dict:
    """
    一个工具，同时完成搜索与抓取。

    参数说明见 WEB_SEARCH_TOOL。永远返回结构化 dict，不抛异常。
    """
    started = time.time()
    url = str(url or "").strip()

    # 直接读 URL 模式
    if url:
        result = fetch_page(url, max_chars)
        result["elapsed_ms"] = _elapsed_ms(started)
        return result

    # 搜索 + 抓取 Top-N 模式
    result = search_web(query, count=count, ori_question=ori_question)
    if not result.get("ok"):
        return result

    fetch_n = _as_int(fetch_top, DEFAULT_FETCH_TOP, 0, 5)
    results = result.get("results", [])
    fetch_n = min(fetch_n, len(results))
    limit = _as_int(max_chars, DEFAULT_MAX_CHARS, 500, 20000)

    fetched = 0
    for item in results[:fetch_n]:
        page = fetch_page(item.get("url", ""), limit)
        item["fetch_ok"] = bool(page.get("ok"))
        if page.get("ok"):
            item["content"] = page.get("content", "")
            item["content_chars"] = page.get("content_chars", 0)
            item["content_truncated"] = page.get("content_truncated", False)
            item["fetch_title"] = page.get("title", "")
            fetched += 1
        else:
            item["content"] = ""
            item["fetch_error"] = page.get("error", "")

    result.update({
        "fetch_top": fetch_n,
        "fetched": fetched,
        "max_chars": limit,
        "elapsed_ms": _elapsed_ms(started),
    })
    return result


# ============================================================================
# 5. 命令行入口（单独验证工具）
# ============================================================================

def _force_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def _print_human(result: dict) -> None:
    if not result.get("ok"):
        print(f"[失败] {result.get('error', '未知错误')}", file=sys.stderr)
        return

    mode = result.get("mode")
    if mode == "fetch":
        print(f"URL  : {result.get('url')}")
        print(f"标题 : {result.get('title')}")
        print(f"字符 : {result.get('content_chars')}"
              + ("（已截断）" if result.get("content_truncated") else ""))
        print(f"耗时 : {result.get('elapsed_ms')}ms")
        print("-" * 70)
        print((result.get("content") or "")[:2000])
        return

    print(f"搜索 : {result.get('query')}")
    print(f"结果 : {result.get('count')} 条   抓取全文 : {result.get('fetched', 0)} 条"
          f"   耗时 : {result.get('elapsed_ms')}ms")
    print("=" * 70)
    for index, item in enumerate(result.get("results", []), 1):
        print(f"[{index}] {item.get('title')}")
        print(f"    URL  : {item.get('url')}")
        print(f"    站点 : {item.get('site_name')}    时间 : {item.get('date')}"
              f"    相关度 : {item.get('rerank_score')}")
        print(f"    摘要 : {(item.get('summary') or item.get('snippet') or '')[:400]}")
        if item.get("fetch_ok"):
            print(f"    全文 : {item.get('content_chars')} 字符"
                  + ("（已截断）" if item.get("content_truncated") else ""))
        elif item.get("fetch_error"):
            print(f"    抓取失败 : {item.get('fetch_error')}")
        print("-" * 70)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="DeepSeek Search + Fetch 联网工具（agent 唯一工具）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--query", default="", help="搜索词")
    parser.add_argument("--url", default="", help="直接读取的网页 URL")
    parser.add_argument("--count", default=DEFAULT_COUNT, type=int, help="搜索结果数 1~50")
    parser.add_argument("--fetch-top", default=DEFAULT_FETCH_TOP, type=int,
                        help="对前 N 条搜索结果抓取全文 0~5")
    parser.add_argument("--max-chars", default=DEFAULT_MAX_CHARS, type=int,
                        help="单页正文最大字符数")
    parser.add_argument("--json", action="store_true", help="输出完整 JSON")
    parser.add_argument("--self-test", action="store_true", help="运行一次真实 API 自检")
    args = parser.parse_args(argv)

    _force_utf8()

    if args.self_test:
        result = web_search(query="DeepSeek API documentation",
                            count=2, fetch_top=1, max_chars=1500)
        _print_human(result)
        ok = bool(result.get("ok")) and bool(result.get("results"))
        print("自检通过" if ok else "自检失败")
        return 0 if ok else 1

    if not args.query.strip() and not args.url.strip():
        parser.print_help()
        return 2

    result = web_search(query=args.query, url=args.url, count=args.count,
                        fetch_top=args.fetch_top, max_chars=args.max_chars)
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    else:
        _print_human(result)
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
