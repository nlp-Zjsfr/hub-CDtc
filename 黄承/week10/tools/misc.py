"""
两个「小而关键」的辅助能力：当前时间 与 表达式计算。

为什么一个联网调研 Agent 需要它们：
  · 时间：模型自己不知道「今天几号」。用户说「最近」「今年」时，
    必须有个权威来源把相对时间钉成具体日期，否则搜索词会带上错误的年份。
  · 计算：搜索结果里全是数字（营收、增幅、汇率），把加减乘除交给模型心算
    很容易出错。交给工具算，结果可复现，也不受模型数学能力波动影响。
"""

from __future__ import annotations

import ast
import math
import operator
import time
from datetime import datetime, timedelta, timezone

try:  # Windows 上 tzdata 可能缺失，缺失时降级到固定偏移
    from zoneinfo import ZoneInfo
except ImportError:  # pragma: no cover
    ZoneInfo = None

_WEEKDAY_CN = "一二三四五六日"


# ---------------------------------------------------------------- 当前时间

def _tzinfo(name: str):
    if ZoneInfo is not None:
        try:
            return ZoneInfo(name)
        except Exception:  # noqa: BLE001 - 未知时区名，落到下面兜底
            pass
    # 兜底：只认 UTC 与东八区，够用且不依赖 tzdata
    if name.upper() in ("UTC", "GMT"):
        return timezone.utc
    return timezone(timedelta(hours=8))


def get_current_time(timezone_name: str = "Asia/Shanghai") -> dict:
    """
    返回当前的日期与时间。

    timezone_name 时区名，默认 Asia/Shanghai（东八区）。也接受 UTC。
    """
    tz = _tzinfo(timezone_name)
    now = datetime.now(tz)
    weekday = "星期" + _WEEKDAY_CN[now.weekday()]

    content = (
        f"当前时间（{timezone_name}）：{now.strftime('%Y-%m-%d %H:%M:%S')} {weekday}\n"
        f"ISO 日期：{now.strftime('%Y-%m-%d')}"
    )
    return {
        "ok": True, "error_type": None, "latency_ms": 0,
        "content": content,
        "data": {
            "date": now.strftime("%Y-%m-%d"),
            "time": now.strftime("%H:%M:%S"),
            "weekday": weekday,
            "timezone": timezone_name,
            "timestamp": int(now.timestamp()),
        },
    }


# ---------------------------------------------------------------- 表达式计算

_BIN_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {
    "abs": abs, "round": round, "min": min, "max": max, "sum": sum,
    "sqrt": math.sqrt, "log": math.log, "log10": math.log10, "exp": math.exp,
    "sin": math.sin, "cos": math.cos, "tan": math.tan, "floor": math.floor,
    "ceil": math.ceil, "pow": pow,
}
_CONSTS = {"pi": math.pi, "e": math.e}


def _eval_node(node: ast.AST):
    """白名单求值：只允许数字、四则运算、幂与少量数学函数，绝不 eval。"""
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError(f"不支持的常量：{node.value!r}")
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        return _BIN_OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    if isinstance(node, ast.Name):
        if node.id in _CONSTS:
            return _CONSTS[node.id]
        raise ValueError(f"未知的名称：{node.id}")
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCS:
            raise ValueError("只允许调用有限的数学函数（abs/round/sqrt/log/...）")
        if node.keywords:
            raise ValueError("不允许关键字参数")
        return _FUNCS[node.func.id](*[_eval_node(a) for a in node.args])
    if isinstance(node, (ast.Tuple, ast.List)):
        return [_eval_node(e) for e in node.elts]
    raise ValueError(f"不支持的表达式片段：{type(node).__name__}")


def calculate(expression: str) -> dict:
    """
    计算一个算术表达式。

    expression 用 Python 写法的算式，例如 (1234-987)/987*100 或 sqrt(2)*100。
    只支持 + - * / // % ** 、括号、以及 sqrt/log/abs/round/min/max 等。
    """
    expr = (expression or "").strip()
    if not expr:
        return {"ok": False, "error_type": "bad_args", "latency_ms": 0, "data": None,
                "content": "expression 不能为空。"}

    t0 = time.perf_counter()
    try:
        tree = ast.parse(expr, mode="eval")
        value = _eval_node(tree)
    except (SyntaxError, ValueError, TypeError, ZeroDivisionError, OverflowError) as exc:
        ms = int((time.perf_counter() - t0) * 1000)
        return {"ok": False, "error_type": "bad_args", "latency_ms": ms, "data": None,
                "content": f"表达式无法计算：{type(exc).__name__}: {exc}"}

    ms = int((time.perf_counter() - t0) * 1000)
    if isinstance(value, float):
        shown = round(value, 10)
    else:
        shown = value
    return {"ok": True, "error_type": None, "latency_ms": ms,
            "content": f"{expr} = {shown}",
            "data": {"expression": expr, "result": shown}}
