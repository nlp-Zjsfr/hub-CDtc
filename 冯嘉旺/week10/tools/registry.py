from tools.search import web_search

TOOL_IMPLS = {"web_search": web_search}
TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "联网搜索网页，适用于近期事件、实时信息或需要核实来源的问题。返回标题、摘要、链接和日期。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "具体简洁的搜索关键词"}
                },
                "required": ["query"],
            },
        },
    }
]


def get_python_schema():
    return TOOL_SPECS


def dispatch(name, args):
    tool = TOOL_IMPLS.get(name)
    if tool is None:
        return {"ok": False, "error": "未知工具"}
    try:
        return tool(**args)
    except (TypeError, ValueError) as exc:
        return {"ok": False, "error": f"工具参数错误：{exc}"}
    except Exception:
        return {"ok": False, "error": "工具执行失败"}
