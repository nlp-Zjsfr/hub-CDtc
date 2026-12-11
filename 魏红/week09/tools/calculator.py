# -*- coding: utf-8 -*-
"""
计算器工具 calculate：所有数学计算都交给它，模型不心算。

不用 eval：表达式是模型生成的，属于不可信输入。这里用 ast 解析成语法树，
只允许"数字、四则/整除/取余/乘方、括号、正负号、几个白名单函数"，其余一律拒绝。
"""
import ast
import math
import operator
import time

from . import messages

MAX_LEN = 200          # 表达式最长字符数
MAX_EXPONENT = 1000    # 乘方指数上限，防止 9**9**9 算死进程


class CalcError(Exception):
    """表达式不合法或超出安全限制。"""


class SafeEvaluator:
    """遍历语法树求值；遇到白名单以外的节点就抛 CalcError。"""

    BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
              ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
              ast.Mod: operator.mod, ast.Pow: operator.pow}
    UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
    FUNCS = {"abs": abs, "round": round, "min": min, "max": max, "sqrt": math.sqrt}

    def evaluate(self, expression):
        tree = ast.parse(expression, mode="eval")
        return self._visit(tree.body)

    def _visit(self, node):
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise CalcError("只能出现数字")
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in self.BINARY:
            left, right = self._visit(node.left), self._visit(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
                raise CalcError(f"乘方指数不能超过 {MAX_EXPONENT}")
            return self.BINARY[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in self.UNARY:
            return self.UNARY[type(node.op)](self._visit(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id in self.FUNCS and not node.keywords:
            args = []
            for a in node.args:
                args.append(self._visit(a))
            return self.FUNCS[node.func.id](*args)
        raise CalcError(f"不支持的写法：{type(node).__name__}")


_EVALUATOR = SafeEvaluator()


def _result(ok, content, error_type=None, started=0.0, data=None):
    return {"ok": ok, "content": content, "error_type": error_type,
            "latency_ms": int((time.perf_counter() - started) * 1000), "data": data}


def calculate(expression):
    """计算纯算术表达式，返回统一结构 {ok, content, error_type, latency_ms, data}。"""
    started = time.perf_counter()
    text = str(expression or "").strip()
    example = 'calculate(expression="round(1480*300*1.005, 2)")'
    if not text:
        return _result(False, messages.param_block("calculate", "expression", "非空算术表达式", text, example),
                       "exec_error", started)
    if len(text) > MAX_LEN:
        return _result(False, messages.param_block("calculate", "expression", f"不超过 {MAX_LEN} 字符", f"{len(text)} 字符", example),
                       "exec_error", started)
    try:
        value = _EVALUATOR.evaluate(text)
    except ZeroDivisionError:
        return _result(False, messages.fail_block("计算", "除数为 0", ["检查分母是否写错"]), "exec_error", started)
    except (CalcError, SyntaxError, ValueError, TypeError, OverflowError) as e:
        return _result(False, messages.param_block(
            "calculate", "expression", "纯算术式（数字、+ - * / // % **、括号、abs/round/min/max/sqrt）",
            f"{text}（{e}）", "百分数先写成小数：5% → 0.05；不要带中文和单位"), "exec_error", started)
    if isinstance(value, int) and len(str(abs(value))) > 256:
        return _result(False, messages.fail_block("计算", "整数结果过大", ["改用更小的数"]), "exec_error", started)

    shown = f"{value:.12g}" if isinstance(value, float) else str(value)
    items = []
    if isinstance(value, float) and shown != repr(value):
        items.append(f"浮点精确值：{value!r}")
    content = messages.ok_block("计算", f"{text} = {shown}", items=items, source="本地 AST 白名单计算器",
                                note="只做算术，不带单位；写回答时补上单位，别漏了佣金等其他项。")
    return _result(True, content, None, started, {"value": value})


if __name__ == "__main__":
    import sys
    print(calculate(" ".join(sys.argv[1:]) or "1+1")["content"])
