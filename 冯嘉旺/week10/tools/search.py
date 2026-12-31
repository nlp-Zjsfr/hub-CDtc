from common.llm_client import post_json


def web_search(query):
    """执行联网搜索，返回便于模型引用的标题、摘要和链接。"""
    if not isinstance(query, str) or not query.strip():
        return {"ok": False, "error": "搜索词不能为空"}
    try:
        data = post_json(
            "https://api.deepseek.com/v1/tools/search",
            {
                "query": query.strip()[:1000],
                "count": 5,
                "need_content": False,
            },
        )
        results = data.get("results")
        if not isinstance(results, list):
            return {"ok": False, "error": "搜索服务返回格式错误"}
        return {
            "ok": True,
            "results": [
                {
                    "title": item.get("title"),
                    "url": item.get("url"),
                    "summary": (item.get("summary") or item.get("snippet") or "")[
                        :1500
                    ],
                    "date": item.get("date"),
                }
                for item in results
                if isinstance(item, dict)
            ],
        }
    except RuntimeError as exc:
        return {"ok": False, "error": str(exc)}
