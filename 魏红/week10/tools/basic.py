# -*- coding: utf-8 -*-
"""辅助工具：当前时间（模型不知道今天几号）与计算器（AST 白名单，不用 eval）。"""
import ast
import math
import operator
import time
from datetime import datetime


def _result(ok, content, error_type=None, started=0.0):
    return {"ok": ok, "content": content, "error_type": error_type, "latency_ms": int((time.perf_counter() - started) * 1000)}


def get_current_time():
    started = time.perf_counter()
    now = datetime.now()
    return _result(True, f"【当前时间】{now.strftime('%Y-%m-%d %H:%M')} 星期{'一二三四五六日'[now.weekday()]}（本机时间）", None, started)


class SafeCalc:
    BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
           ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}
    FUNCS = {"abs": abs, "round": round, "min": min, "max": max, "sqrt": math.sqrt}

    def run(self, expr):
        return self._v(ast.parse(expr, mode="eval").body)

    def _v(self, n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in self.BIN:
            a, b = self._v(n.left), self._v(n.right)
            if isinstance(n.op, ast.Pow) and abs(b) > 1000:
                raise ValueError("指数过大")
            return self.BIN[type(n.op)](a, b)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            v = self._v(n.operand)
            return -v if isinstance(n.op, ast.USub) else v
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in self.FUNCS and not n.keywords:
            args = []
            for a in n.args:
                args.append(self._v(a))
            return self.FUNCS[n.func.id](*args)
        raise ValueError("不支持的写法")


def calculate(expression):
    started = time.perf_counter()
    text = str(expression or "").strip()
    if not text or len(text) > 200:
        return _result(False, "【参数错误】expression 需是 1~200 字符的纯算术式，如 round(1480*300*1.005, 2)。", "param_error", started)
    try:
        value = SafeCalc().run(text)
    except ZeroDivisionError:
        return _result(False, "【计算失败】除数为 0。", "exec_error", started)
    except Exception as e:
        return _result(False, f"【参数错误】只支持数字、+ - * / // % **、括号、abs/round/min/max/sqrt（{e}）。百分数先写成小数。", "param_error", started)
    return _result(True, f"【计算】{text} = {value:.12g}" if isinstance(value, float) else f"【计算】{text} = {value}", None, started)
