"""
计算器工具：Python 实现 + OpenAI schema + 统一分派，一处定义，Agent 循环与 Web 服务共用。

设计模式：注册表（Registry）+ 工厂函数。四个运算的 schema 结构完全一样，
用 _arith_tool 生成，避免复制粘贴四份；dispatch 按 name 分派。
工具永远不抛异常——失败也要变成结构化结果，否则一次报错就把 Agent 循环打断。
"""

import time


def _result(ok: bool, content: str, data=None, error_type: str | None = None) -> dict:
    """统一返回结构：content 回填给模型作观察，data 给前端展示。"""
    return {"ok": ok, "content": content, "data": data, "error_type": error_type, "latency_ms": 0}


# ---------------------------------------------------------------- 工具实现

def add(a: float, b: float) -> dict:
    r = a + b
    return _result(True, f"{a} + {b} = {r}", {"a": a, "b": b, "result": r})


def subtract(a: float, b: float) -> dict:
    r = a - b
    return _result(True, f"{a} - {b} = {r}", {"a": a, "b": b, "result": r})


def multiply(a: float, b: float) -> dict:
    r = a * b
    return _result(True, f"{a} * {b} = {r}", {"a": a, "b": b, "result": r})


def divide(a: float, b: float) -> dict:
    if b == 0:
        return _result(False, "除数为 0，无法计算", error_type="exec_error")
    r = a / b
    return _result(True, f"{a} / {b} = {r}", {"a": a, "b": b, "result": r})


TOOL_IMPLS = {
    "add": add,
    "subtract": subtract,
    "multiply": multiply,
    "divide": divide,
}

# ---------------------------------------------------------------- Schema 定义
# description 是写给模型看的：模型完全靠它决定调哪个工具、传什么参数。

_NUM = {"type": "number", "description": "操作数"}


def _arith_tool(name: str, desc: str) -> dict:
    """加减乘除四个 schema 结构完全一样，用工厂函数生成。"""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {
                "type": "object",
                "properties": {"a": _NUM, "b": _NUM},
                "required": ["a", "b"],
            },
        },
    }


TOOL_SPECS = [
    _arith_tool("add", "计算 a + b，两个数相加。"),
    _arith_tool("subtract", "计算 a - b，a 减去 b。注意顺序，不要反过来减。"),
    _arith_tool("multiply", "计算 a * b，两个数相乘。"),
    _arith_tool("divide", "计算 a / b，a 除以 b。除数 b 不能为 0。"),
]


def get_specs() -> list[dict]:
    return TOOL_SPECS


def dispatch(name: str, args: dict) -> dict:
    """执行一个工具并附上耗时。永不抛异常——失败也变成结构化结果，保证循环不断。"""
    impl = TOOL_IMPLS.get(name)
    if impl is None:
        return _result(False, f"没有名为 {name} 的工具", error_type="exec_error")
    started = time.perf_counter()
    try:
        res = impl(**args)
    except TypeError as e:
        # 模型偶尔会把参数传成字符串，这类「参数幻觉」要作为错误回给模型，让它自行纠正
        res = _result(False, f"参数不匹配：{e}", error_type="exec_error")
    except Exception as e:
        res = _result(False, f"工具执行异常：{type(e).__name__}: {e}", error_type="exec_error")
    res["latency_ms"] = int((time.perf_counter() - started) * 1000)
    return res
