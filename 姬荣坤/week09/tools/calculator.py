#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
calculator.py —— 工具 2：Function Calling 模式的算术计算器
==============================================================

这个文件同时提供三样东西：

1. ``CALCULATOR_TOOL``：OpenAI / DeepSeek Function Calling 格式的工具描述
   （JSON Schema）。agent 直接把它放进 ``tools=[...]`` 里，由大模型决定
   什么时候调用、传什么表达式。
2. ``calculate(expression)``：真正执行计算的 Python 函数。按作业要求使用
   Python 内置的 ``eval``，但在 eval 之前先用 AST 白名单校验，只允许
   数字、四则运算、乘方、取模、括号和少量数学函数，避免执行任意代码。
3. 命令行入口：``python calculator.py "(23*7+5)/2"``，方便单独测试。

支持：
  + - * / // % **、一元正负号、括号
  sqrt / sin / cos / tan / asin / acos / atan
  log / log10 / log2 / exp / floor / ceil / abs / round
  常量 pi / e / tau

不支持：变量赋值、比较、字符串、属性访问、下标、lambda、推导式等。
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import sys

# ============================================================================
# 1. Function Calling 工具描述（给大模型看的 JSON Schema）
# ============================================================================

CALCULATOR_TOOL = {
    "type": "function",
    "function": {
        "name": "calculate",
        "description": (
            "计算一个 Python 算术表达式并返回精确结果。"
            "支持 + - * / // % **、括号，以及 sqrt/sin/cos/tan/log/log10/"
            "log2/exp/floor/ceil/abs/round 和常量 pi/e。"
            "凡是要做算术，都必须调用本工具，不要心算。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": (
                        "合法的算术表达式，例如 (23*7+5)/2、sqrt(16)+2**10、"
                        "round(pi, 4)。只能包含数字、运算符、括号和允许的函数。"
                    ),
                }
            },
            "required": ["expression"],
            "additionalProperties": False,
        },
    },
}

# ============================================================================
# 2. 安全 eval
# ============================================================================

_ALLOWED_CONSTANTS = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}

_ALLOWED_FUNCS = {
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "exp": math.exp,
    "floor": math.floor,
    "ceil": math.ceil,
    "abs": abs,
    "round": round,
}

# 函数名 -> (最少参数, 最多参数)
_FUNC_ARITY = {
    "log": (1, 2),      # log(x) 或 log(x, base)
    "round": (1, 2),    # round(x) 或 round(x, ndigits)
}

_ALLOWED_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv,
                   ast.Mod, ast.Pow)
_ALLOWED_UNARYOPS = (ast.UAdd, ast.USub)
_MAX_EXPRESSION_LEN = 500
_MAX_POW_EXPONENT = 1000


class CalculatorError(ValueError):
    """表达式不合法或计算失败。"""


class _Validator(ast.NodeVisitor):
    """AST 白名单校验器：只放行算术表达式需要的节点。"""

    def visit_Expression(self, node: ast.Expression) -> None:
        self.visit(node.body)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        if not isinstance(node.op, _ALLOWED_BINOPS):
            raise CalculatorError(f"不支持的运算符：{type(node.op).__name__}")
        if isinstance(node.op, ast.Pow):
            if not (isinstance(node.right, ast.Constant)
                    and isinstance(node.right.value, (int, float))):
                raise CalculatorError("乘方的指数必须是数字常量")
            if abs(node.right.value) > _MAX_POW_EXPONENT:
                raise CalculatorError(f"乘方指数过大（上限 {_MAX_POW_EXPONENT}）")
        self.visit(node.left)
        self.visit(node.right)

    def visit_UnaryOp(self, node: ast.UnaryOp) -> None:
        if not isinstance(node.op, _ALLOWED_UNARYOPS):
            raise CalculatorError(f"不支持的一元运算符：{type(node.op).__name__}")
        self.visit(node.operand)

    def visit_Constant(self, node: ast.Constant) -> None:
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise CalculatorError("只允许整数或浮点数常量")

    def visit_Name(self, node: ast.Name) -> None:
        if node.id not in _ALLOWED_CONSTANTS:
            raise CalculatorError(
                f"未知名称 {node.id!r}；只允许常量 {sorted(_ALLOWED_CONSTANTS)}"
            )

    def visit_Call(self, node: ast.Call) -> None:
        if not isinstance(node.func, ast.Name) or node.func.id not in _ALLOWED_FUNCS:
            raise CalculatorError("只允许调用白名单内的数学函数")
        if node.keywords:
            raise CalculatorError("函数调用不支持关键字参数")
        low, high = _FUNC_ARITY.get(node.func.id, (1, 1))
        if not low <= len(node.args) <= high:
            raise CalculatorError(
                f"函数 {node.func.id} 需要 {low}~{high} 个参数，"
                f"收到 {len(node.args)} 个"
            )
        for arg in node.args:
            self.visit(arg)

    def generic_visit(self, node: ast.AST) -> None:
        raise CalculatorError(f"表达式中不允许 {type(node).__name__} 节点")


def _format_number(value) -> str:
    """把结果格式化成适合展示的字符串。"""
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value.is_integer() and abs(value) < 1e16:
            return str(int(value))
        return f"{value:.12g}"
    return str(value)


def calculate(expression: str) -> dict:
    """
    计算算术表达式，返回结构化结果（永远不抛异常）。

    返回示例::

        {"ok": True, "tool": "calculate", "expression": "(23*7+5)/2",
         "result": 83.0, "result_text": "83"}

        {"ok": False, "tool": "calculate", "expression": "__import__('os')",
         "error": "..."}
    """
    expression = str(expression).strip()
    if not expression:
        return {"ok": False, "tool": "calculate", "expression": expression,
                "error": "表达式为空"}
    if len(expression) > _MAX_EXPRESSION_LEN:
        return {"ok": False, "tool": "calculate", "expression": expression,
                "error": f"表达式过长（上限 {_MAX_EXPRESSION_LEN} 字符）"}

    try:
        tree = ast.parse(expression, mode="eval")
        _Validator().visit(tree)
        # 作业要求：使用 Python 的 eval 做算术运算。
        # globals 里清空 __builtins__，locals 只给白名单常量与函数。
        result = eval(  # noqa: S307  （已做 AST 白名单校验）
            compile(tree, "<calculate>", "eval"),
            {"__builtins__": {}},
            {**_ALLOWED_CONSTANTS, **_ALLOWED_FUNCS},
        )
    except CalculatorError as exc:
        return {"ok": False, "tool": "calculate", "expression": expression,
                "error": str(exc)}
    except SyntaxError as exc:
        return {"ok": False, "tool": "calculate", "expression": expression,
                "error": f"语法错误：{exc.msg}"}
    except ZeroDivisionError:
        return {"ok": False, "tool": "calculate", "expression": expression,
                "error": "除数不能为 0"}
    except (OverflowError, ValueError) as exc:
        return {"ok": False, "tool": "calculate", "expression": expression,
                "error": f"计算失败：{exc}"}
    except Exception as exc:  # 兜底：工具永远返回结构化结果
        return {"ok": False, "tool": "calculate", "expression": expression,
                "error": f"{type(exc).__name__}: {exc}"}

    if isinstance(result, complex):
        return {"ok": False, "tool": "calculate", "expression": expression,
                "error": "结果不是实数"}

    return {
        "ok": True,
        "tool": "calculate",
        "expression": expression,
        "result": result,
        "result_text": _format_number(result),
    }


# ============================================================================
# 3. 命令行入口（方便单独验证工具）
# ============================================================================

def _force_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Function Calling 计算器：用 eval 计算算术表达式（AST 白名单校验）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("expression", nargs="*", help="要计算的表达式，如 \"(23*7+5)/2\"")
    parser.add_argument("--json", action="store_true", help="只输出一行 JSON")
    parser.add_argument("--self-test", action="store_true", help="运行内置自检用例")
    args = parser.parse_args(argv)

    _force_utf8()

    if args.self_test:
        cases = [
            ("(23*7+5)/2", True),
            ("sqrt(16)+2**10", True),
            ("round(pi, 4)", True),
            ("1/0", False),
            ("__import__('os').system('echo hacked')", False),
            ("1+", False),
        ]
        all_ok = True
        for expression, should_succeed in cases:
            result = calculate(expression)
            ok = result["ok"] == should_succeed
            all_ok &= ok
            print(f"[{'PASS' if ok else 'FAIL'}] {expression!r} -> {result}")
        print("\n自检通过" if all_ok else "\n自检失败")
        return 0 if all_ok else 1

    expression = " ".join(args.expression).strip()
    if not expression:
        parser.print_help()
        return 2

    result = calculate(expression)
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    elif result["ok"]:
        print(f"{result['expression']} = {result['result_text']}")
    else:
        print(f"计算失败：{result['error']}", file=sys.stderr)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
