"""
工具注册表：一处定义 schema，循环与前端共用。

工具描述（description）不是写给老师看的，是写给模型看的——模型完全靠它决定调
哪个工具。所以每条描述都写清「什么时候用、返回什么、什么时候不该用」。
"""

from . import kb, intent, dedupe, ticket

# ---------------------------------------------------------------- 工具实现

TOOL_IMPLS = {
    "search_kb": kb.search_kb,
    "get_kb_entry": kb.get_kb_entry,
    "list_kb_categories": kb.list_kb_categories,
    "classify_intent": intent.classify_intent,
    "merge_duplicates": dedupe.merge_duplicates,
    "create_ticket": ticket.create_ticket,
}

_STR = {"type": "string"}
_INT = {"type": "integer"}

# ---------------------------------------------------------------- Schema 定义

TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "search_kb",
            "description": "在本地客服知识库（FAQ）中做语义检索，返回与用户问题最相近的前若干条，"
                           "带相似度分数和条目 id。任何「政策/流程/时效/费用是什么」的问题都应先用它检索。"
                           "它只排序打分、不返回完整答案，需要答案请再用 get_kb_entry 取正文。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "用户的检索意图，一句话，如「退款多久到账」"},
                    "top_k": {"type": "integer", "description": "返回条数，默认 5，最多 20"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_kb_entry",
            "description": "按条目 id（形如 FAQ-009）读取某条 FAQ 的完整正文。"
                           "必须先用 search_kb 拿到 id，不要凭空构造 id。",
            "parameters": {
                "type": "object",
                "properties": {
                    "entry_id": {"type": "string", "description": "FAQ 条目 id，如 FAQ-009"},
                },
                "required": ["entry_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_kb_categories",
            "description": "列出本地知识库的分类概览（每个分类有多少条、标题示例）。"
                           "用于回答「你们能解答哪些方面的问题」这类总览性问题；不要用它来查具体答案。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "classify_intent",
            "description": "判断用户这句话属于哪个客服意图（退款售后 / 物流配送 / 发票 / 账号登录 / "
                           "会员积分 / 支付 / 投诉建议）。用于路由：先知道「该走哪条链路」，再决定检索还是建单。",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "要识别意图的用户原话"},
                },
                "required": ["question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "merge_duplicates",
            "description": "把一批用户反馈/工单文本做语义去重，输出「其实是同一件事」的分组，"
                           "以及相似但需人工复核的候选对。用于整理反馈、发现重复投诉。"
                           "只在需要处理「多条文本两两比对」时使用，单条问题不要用它。",
            "parameters": {
                "type": "object",
                "properties": {
                    "items": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "待去重的文本数组，每条一个字符串，一次最多 64 条。",
                    },
                    "threshold_high": {"type": "number", "description": "自动合并阈值，默认取模型阈值（约 0.89）"},
                    "threshold_low": {"type": "number", "description": "人工复核下限，默认比高阈值低 0.2"},
                },
                "required": ["items"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_ticket",
            "description": "创建一张客服工单并返回工单号。当问题无法通过知识库自助解决、"
                           "或用户明确要求投诉/报修/人工处理时使用。这是写操作，摘要要具体。",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string", "description": "一句话说明问题，如「物流停滞 5 天未更新」"},
                    "priority": {"type": "string", "enum": ["低", "中", "高"], "description": "优先级，默认 中"},
                    "contact": {"type": "string", "description": "联系方式（手机号/邮箱），可选"},
                    "category": {"type": "string", "description": "问题分类，如 退款售后 / 物流配送，可选"},
                },
                "required": ["summary"],
            },
        },
    },
]

TOOL_NAMES = [s["function"]["name"] for s in TOOL_SPECS]


def get_specs(names: list[str] | None = None) -> list[dict]:
    """取工具 schema。传 names 可以只暴露一部分（用来演示「去掉一个工具它会怎么坏」）。"""
    if not names:
        return TOOL_SPECS
    wanted = set(names)
    return [s for s in TOOL_SPECS if s["function"]["name"] in wanted]


def dispatch(name: str, args: dict) -> dict:
    """
    执行一个工具。永远不抛异常——失败也要变成结构化结果，
    否则一次报错就把整条 Agent 循环打断，看不到「失败后怎么恢复」。
    """
    impl = TOOL_IMPLS.get(name)
    if impl is None:
        return {"ok": False, "content": f"没有名为 {name} 的工具",
                "error_type": "exec_error", "latency_ms": 0, "data": None}
    try:
        return impl(**(args or {}))
    except TypeError as e:
        return {"ok": False, "content": f"参数不匹配：{e}",
                "error_type": "exec_error", "latency_ms": 0, "data": None}
    except Exception as e:  # 兜底，保证循环不断
        return {"ok": False, "content": f"工具执行异常：{type(e).__name__}: {e}",
                "error_type": "exec_error", "latency_ms": 0, "data": None}
