"""研究工具：年报检索、精确取数、安全计算器、图谱查询。

统一返回 {ok, content, error_type, latency_ms}，节点/子代理都不用写 if。
数字一律由代码从年报切片里取、由计算器算 —— 模型只能「挑名字」和「拼表达式」。
"""

from __future__ import annotations

import ast
import operator
import time

import corpus


def _ok(content: str, t0: float, **extra) -> dict:
    return {"ok": True, "content": content, "error_type": None,
            "latency_ms": int((time.perf_counter() - t0) * 1000), **extra}


def _err(content: str, error_type: str, t0: float, **extra) -> dict:
    return {"ok": False, "content": content, "error_type": error_type,
            "latency_ms": int((time.perf_counter() - t0) * 1000), **extra}


# ---------------------------------------------------------------- 检索

def search_report(query: str, company: str = "", year: str = "", top_k: int = 3) -> dict:
    t0 = time.perf_counter()
    if not (query or "").strip():
        return _err("query 不能为空", "bad_args", t0)
    hits = corpus.search(query, company=company, year=str(year or ""), top_k=top_k)
    if not hits:
        return _ok(f"查不到与「{query}」相关的段落（company={company or '全部'}，year={year or '全部'}）。"
                   "请如实说明查不到，不要用记忆补充。", t0, data=[])
    lines = []
    for i, h in enumerate(hits, 1):
        lines.append(f"[{i}] {h['company']} {h['year']}年 第{h['page']}页 · {h['section']}\n    {h['text']}")
    return _ok("\n".join(lines), t0, data=hits)


# ---------------------------------------------------------------- 精确取数

def lookup_item(company: str, year: str, item: str) -> dict:
    t0 = time.perf_counter()
    if not company or not year or not item:
        return _err("lookup_item 需要 company / year / item 三个参数", "bad_args", t0)
    if item not in corpus.LINE_ITEMS:
        return _ok(f"行项目「{item}」不在菜单里。菜单：{'、'.join(corpus.LINE_ITEMS)}。"
                   "请如实说该项没有，不要编数。", t0, data=None)
    got = corpus.lookup_item(company, year, item)
    if not got:
        return _ok(f"材料里取不到 {company} {year} 年的「{item}」（PDF 解析拆散或没有披露）。"
                   "请如实说明缺口。", t0, data=None)
    return _ok(f"{company} {year} 年 {got['label']} = {got['value']}（第 {got['page']} 页，{got['block_type']}）",
               t0, data=got)


# ---------------------------------------------------------------- 计算器

_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
}


def _eval(node) -> float:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _eval(node.operand)
        return -v if isinstance(node.op, ast.USub) else v
    raise ValueError(f"不支持的表达式元素：{type(node).__name__}")


def calculate(expression: str) -> dict:
    t0 = time.perf_counter()
    if not (expression or "").strip():
        return _err("expression 不能为空", "bad_args", t0)
    try:
        value = _eval(ast.parse(expression, mode="eval"))
    except ZeroDivisionError:
        return _err("除数为 0", "exec_error", t0)
    except (SyntaxError, ValueError) as e:
        return _err(f"表达式不合法：{e}（只支持数字与 + - * / // % **）", "bad_args", t0)
    return _ok(f"{value:.6g}", t0, value=value)


# ---------------------------------------------------------------- 图谱

def query_graph(question: str, year: str = "") -> dict:
    t0 = time.perf_counter()
    if not (question or "").strip():
        return _err("question 不能为空", "bad_args", t0)
    edges = corpus.query_graph(question, year=str(year or ""))
    if not edges:
        return _ok("图谱里没有与问句中实体直接相连的边（实体没认出来，或该年份没有披露）。", t0, data=[])
    lines = []
    for e in edges:
        page = f"第{e['page']}页" if e["page"] else "页码未定位"
        lines.append(f"{e['src']} -[{e['rel']}]-> {e['dst']}（{e['doc']} {e['year'] or '年份未标注'}，{page}）"
                     f"\n    证据：{e['evidence']}")
    return _ok("\n".join(lines), t0, data=edges)


# ---------------------------------------------------------------- schema

TOOL_SPECS = {
    "search_report": {
        "type": "function",
        "function": {
            "name": "search_report",
            "description": (
                "在本课年报语料里按关键词检索最相关的段落，返回带「公司 年份 页码」的片段。"
                "用于找表述、找口径依据；精确数字请用 lookup_item。"
                "查不到时会明确说查不到——此时如实说明，不要编造。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索问句（只写问什么，公司年份用下面两个参数传）"},
                    "company": {"type": "string", "description": "公司简称，如 太极股份 / 海康威视；可省略"},
                    "year": {"type": "string", "description": "年份，如 2023 / 2024；可省略"},
                    "top_k": {"type": "integer", "description": "返回条数，默认 3，最多 5"},
                },
                "required": ["query"],
            },
        },
    },
    "lookup_item": {
        "type": "function",
        "function": {
            "name": "lookup_item",
            "description": (
                "按行项目菜单精确取一个数字（代码从年报切片里取，模型不写数字）。"
                "返回「数值 + 页码」。菜单里没有能回答问题的项时如实说明缺口，不要编数。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "company": {"type": "string", "description": "公司简称"},
                    "year": {"type": "string", "description": "年份"},
                    "item": {"type": "string", "description": "行项目名，必须来自菜单（如 营业收入 / 研发投入占营业收入比例）"},
                },
                "required": ["company", "year", "item"],
            },
        },
    },
    "calculate": {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "安全计算四则运算表达式（只支持数字与 + - * / // % ** 和括号）。派生比例、差值、倍数都用它算，不要心算。",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string", "description": "算术表达式，如 590390855.68 / 7836223365.82 * 100"}},
                "required": ["expression"],
            },
        },
    },
    "query_graph": {
        "type": "function",
        "function": {
            "name": "query_graph",
            "description": "查控股 / 实际控制关系图（一跳）。用于「这几家是什么关系」「控股股东是谁」这类关系问题。",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "含公司名或简称的问句"},
                    "year": {"type": "string", "description": "年份；可省略"},
                },
                "required": ["question"],
            },
        },
    },
}

IMPLS = {
    "search_report": search_report,
    "lookup_item": lookup_item,
    "calculate": calculate,
    "query_graph": query_graph,
}

# 子代理永远拿不到的工具（「权限只减不增」的硬闸）：派发类、问用户类。
DELEGATION_ONLY = {"delegate_task", "check_subagent", "wait_subagent", "ask_user"}


def openai_tools(names: list[str] | None = None) -> list[dict]:
    """把工具名换成 OpenAI schema；names=None 表示全部研究工具。"""
    if names is None:
        names = list(TOOL_SPECS)
    return [TOOL_SPECS[n] for n in names if n in TOOL_SPECS]


def dispatch(name: str, args: dict) -> dict:
    impl = IMPLS.get(name)
    if impl is None:
        return {"ok": False, "content": f"没有名为 {name} 的工具。可用：{', '.join(TOOL_SPECS)}。不要编造。",
                "error_type": "exec_error", "latency_ms": 0}
    try:
        return impl(**(args or {}))
    except TypeError as e:
        return {"ok": False, "content": f"工具 `{name}` 参数不匹配：{e}。请按 schema 重发。不要编造。",
                "error_type": "exec_error", "latency_ms": 0}
    except Exception as e:
        return {"ok": False, "content": f"工具 `{name}` 执行异常：{type(e).__name__}: {e}。不要编造。",
                "error_type": "exec_error", "latency_ms": 0}


# ---------------------------------------------------------------- 派发类工具的 schema

DELEGATE_SPEC = {
    "type": "function",
    "function": {
        "name": "delegate_task",
        "description": (
            "派一个子代理去独立完成一个子任务，立刻返回回执（编号），不等待结果；"
            "子代理干完后，结论会作为「新的一轮」自动送回来。"
            "子代理看不到主对话（除非 context_mode=fork），只看到你写在 task 里的任务说明——"
            "所以 task 必须自包含：要查哪家公司、哪一年、哪个行项目、交什么格式。"
            "子代理只能用 tools 里列出的工具，且不能比父代理多。"
            "适合：能独立回答的小问题（如「取某公司某年某个数」），一次派多个并行。"
            "不适合：需要主对话上下文才能判断的事，或一句话就能答完的事。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "task": {"type": "string", "description": "任务说明（自包含）：要查什么、交什么"},
                "role": {"type": "string", "description": "角色名，如 researcher / checker；可省略"},
                "context_mode": {"type": "string", "enum": ["blank", "fork"],
                                 "description": "blank=空白对话只给任务（默认）；fork=复制父级已完成的轮次"},
                "output_format": {"type": "string", "enum": ["text", "json"],
                                  "description": "text=一段结论；json=按 output_schema 交回 JSON"},
                "output_schema": {"type": "object",
                                  "description": "output_format=json 时的结构约束：{required:[...], properties:{字段:{type:'string'}}}"},
                "tools": {"type": "array", "items": {"type": "string"},
                          "description": "子代理可用的工具名（只能是父级可用工具的子集，不能含派发类）"},
                "max_steps": {"type": "integer", "description": "子代理最多几步工具调用"},
                "timeout_s": {"type": "number", "description": "子代理墙钟超时（秒）"},
            },
            "required": ["task"],
        },
    },
}

CHECK_SPEC = {
    "type": "function",
    "function": {
        "name": "check_subagent",
        "description": "查一个子代理的当前状态/进度（不阻塞）。传空 run_id 表示看所有子代理。",
        "parameters": {
            "type": "object",
            "properties": {"run_id": {"type": "string", "description": "delegate_task 回执里的编号，如 tm-a1b2c3；留空看全部"}},
            "required": [],
        },
    },
}

WAIT_SPEC = {
    "type": "function",
    "function": {
        "name": "wait_subagent",
        "description": "等子代理干完（最多等 timeout_s 秒），返回已完成者的结论。只在真的需要结果才能继续时用。",
        "parameters": {
            "type": "object",
            "properties": {
                "run_id": {"type": "string", "description": "要等的编号；留空=等任意一个完成"},
                "timeout_s": {"type": "number", "description": "最多等多少秒，默认 30"},
            },
            "required": [],
        },
    },
}