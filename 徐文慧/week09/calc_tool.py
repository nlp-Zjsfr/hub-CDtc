"""
计算器工具：用 Python 严谨求值，不让大模型自己心算。

安全约束：
  只接受数字、括号和 + - * / **，用 ast 解析后递归计算。
  不用 eval() / exec()，避免模型把表达式写成任意 Python 代码。
"""

from __future__ import annotations

import ast
import operator
import time
from typing import Any

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}
_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

# 给模型看的 schema：名字、参数、描述都是提示词的一部分。
TOOL_SPEC = {
    "type": "function",
    "function": {
        "name": "calculate",
        "description": (
            "精确计算数学表达式。凡涉及加减乘除、乘方、百分比、多步运算，"
            "必须调用本工具，禁止心算或凭记忆给出数字。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": (
                        "可求值的表达式，只含数字、括号和 + - * / ** %。"
                        "示例：(15.8-12.35)/12.35*100"
                    ),
                }
            },
            "required": ["expression"],
        },
    },
}


def _normalize(expression: str) -> str:
    expr = (expression or "").strip()
    expr = expr.replace("×", "*").replace("÷", "/").replace("ｘ", "*")
    expr = expr.replace("（", "(").replace("）", ")")
    expr = expr.replace("，", ",").replace(" ", "")
    expr = expr.replace("%", "/100")
    return expr


def _eval_node(node: ast.AST) -> float | int:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Div) and right == 0:
            raise ZeroDivisionError("除数为 0")
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("指数过大，拒绝计算")
        return _BIN_OPS[type(node.op)](left, right)
    raise ValueError("只支持数字和 + - * / ** % 与括号")


def _format_number(value: float | int) -> str:
    if isinstance(value, bool):
        raise ValueError("不支持布尔值")
    if isinstance(value, int) or (isinstance(value, float) and value.is_integer()):
        return str(int(value))
    text = f"{float(value):.10f}".rstrip("0").rstrip(".")
    return text


def calculate(expression: str) -> dict[str, Any]:
    """
    执行一次计算。返回结构与 week9 Agent 循环约定一致：
      ok / content / error_type / latency_ms
    content 会原样塞进模型上下文，所以按提示词来写，而不是堆栈。
    """
    started = time.perf_counter()
    raw = (expression or "").strip()
    expr = _normalize(raw)

    def pack(ok: bool, content: str, error_type: str | None, **extra) -> dict[str, Any]:
        out = {
            "ok": ok,
            "content": content,
            "error_type": error_type,
            "latency_ms": int((time.perf_counter() - started) * 1000),
        }
        out.update(extra)
        return out

    if not expr:
        return pack(
            False,
            "【计算】参数错误：表达式为空。期望示例：`(15.8-12.35)/12.35*100`。不要编造结果。",
            "exec_error",
        )

    try:
        tree = ast.parse(expr, mode="eval")
        value = _eval_node(tree)
        shown = _format_number(value)
        content = (
            f"【计算】表达式 `{raw}` 规范化为 `{expr}`，精确结果是 {shown}。"
            "请直接使用该数字作答，不要自行重算或改写。"
        )
        return pack(True, content, None, value=value, expression=expr)
    except ZeroDivisionError:
        return pack(
            False,
            f"【计算】失败：`{raw}` 出现除数为 0。请检查表达式后换一个合法除法；不要编造结果。",
            "exec_error",
        )
    except SyntaxError as e:
        return pack(
            False,
            f"【计算】参数错误：`{raw}` 不是合法表达式（{e.msg}）。"
            "期望示例：`2+3*4` 或 `(1455-1400)/1400*100`。不要编造结果。",
            "exec_error",
        )
    except Exception as e:
        return pack(
            False,
            f"【计算】参数错误：无法计算 `{raw}`（{e}）。"
            "只支持数字和 + - * / ** % 与括号。不要编造结果。",
            "exec_error",
        )


def dispatch(tool_name: str, args: dict) -> dict[str, Any]:
    if tool_name != "calculate":
        return {
            "ok": False,
            "content": f"【计算】未知工具 `{tool_name}`。当前只有 calculate。不要编造结果。",
            "error_type": "exec_error",
            "latency_ms": 0,
        }
    return calculate(str(args.get("expression", "")))
