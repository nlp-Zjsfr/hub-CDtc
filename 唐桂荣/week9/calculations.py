"""本地计算工具：表达式计算、数值统计和变化率计算，仅使用 Python 标准库。"""

import ast
import math
import operator
import statistics
import time

from . import messages


_BINARY_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_MAX_VALUE = 1e100
_MAX_NUMBERS = 1000


def _number(value: object, label: str) -> int | float:
    """拒绝布尔值、字符串、非有限值和过大的数值，确保结果可写入 JSON。"""
    if type(value) not in (int, float):
        raise ValueError(f"{label} 必须是数值，不能是布尔值或字符串")
    if abs(value) > _MAX_VALUE or not math.isfinite(value):
        raise ValueError(f"{label} 必须是有限实数，且绝对值不超过 1e100")
    return value


def _evaluate(node: ast.AST) -> int | float:
    """仅计算数值、指定的二元运算和正负号，不执行函数、变量或属性访问。"""
    if isinstance(node, ast.Constant):
        return _number(node.value, "表达式中的常量")
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _number(_UNARY_OPS[type(node.op)](_evaluate(node.operand)), "计算结果")
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("乘方指数的绝对值不能超过 100，请缩小指数")
        return _number(_BINARY_OPS[type(node.op)](left, right), "计算结果")
    raise ValueError("只支持数值、括号、+、-、*、/、**；乘方请用 **，不支持变量或函数调用")


def _success(started: float, tag: str, headline: str, data: dict, note: str) -> dict:
    return {
        "ok": True,
        "content": messages.ok_block(
            tag, headline, source="Python 标准库本地计算（输入由调用者提供）",
            as_of=messages.now_str(), note=note,
        ),
        "error_type": None,
        "latency_ms": int((time.perf_counter() - started) * 1000),
        "data": data,
    }


def _failure(started: float, tool: str, error: Exception, example: str) -> dict:
    reason = "除数不能为 0（零的负次幂也不可计算）" if isinstance(error, ZeroDivisionError) else str(error)
    return {
        "ok": False,
        "content": messages.fail_block(
            tool, f"计算失败：{reason}",
            next_steps=[f"检查输入后重新调用，例如 {example}", "无法计算时如实说明原因"],
        ),
        "error_type": "exec_error",
        "latency_ms": int((time.perf_counter() - started) * 1000),
        "data": None,
    }


def calculate_expression(expression: str) -> dict:
    """计算加减乘除、括号、正负号和乘方表达式；不使用 eval。"""
    started = time.perf_counter()
    try:
        if not isinstance(expression, str) or not expression.strip():
            raise ValueError("expression 必须是非空的数学表达式字符串")
        expression = expression.strip()
        if len(expression) > 500:
            raise ValueError("表达式不能超过 500 个字符，请拆分计算")
        tree = ast.parse(expression, mode="eval")
        if sum(1 for _ in ast.walk(tree)) > 100:
            raise ValueError("表达式过于复杂，请拆分为较短的表达式")
        value = _evaluate(tree.body)
    except (ValueError, SyntaxError, ArithmeticError, RecursionError) as error:
        return _failure(started, "calculate_expression", error, 'expression="(1500 * 200) + 50"')
    return _success(
        started, "计算器", f"{expression} = {value}",
        {"expression": expression, "result": value},
        "单位由输入决定，工具不会自动换算单位；小数采用浮点计算，可能存在精度误差。",
    )


def summarize_numbers(numbers: list[float]) -> dict:
    """统计数值列表，标准差使用总体口径（除以 N），单个数值的标准差为 0。"""
    started = time.perf_counter()
    try:
        if not isinstance(numbers, list) or not 1 <= len(numbers) <= _MAX_NUMBERS:
            raise ValueError(f"numbers 必须是包含 1 到 {_MAX_NUMBERS} 个数值的非空列表")
        values = [_number(value, f"numbers[{index}]") for index, value in enumerate(numbers)]
        data = {
            "count": len(values),
            "mean": statistics.fmean(values),
            "minimum": min(values),
            "maximum": max(values),
            "population_stddev": statistics.pstdev(values),
        }
    except (ValueError, ArithmeticError) as error:
        return _failure(started, "summarize_numbers", error, "numbers=[90, 92, 91]")
    return _success(
        started, "数值统计",
        f"数量 {data['count']}；平均值 {data['mean']}；最小值 {data['minimum']}；"
        f"最大值 {data['maximum']}；总体标准差 {data['population_stddev']}",
        data,
        "平均值、极值和标准差的单位与输入相同；请传入同一单位的数据。"
        "标准差采用总体口径（除以 N），不是样本标准差。",
    )


def calculate_percentage_change(start_value: float, end_value: float) -> dict:
    """按 (结束值 - 起始值) / 起始值 × 100% 计算变化率。"""
    started = time.perf_counter()
    try:
        start_value = _number(start_value, "start_value")
        end_value = _number(end_value, "end_value")
        if start_value == 0:
            raise ValueError("start_value 不能为 0：变化率的分母为 0，无法定义；请核对起始值")
        change = _number(end_value - start_value, "变化量")
        percentage = _number(change / start_value * 100, "变化率")
    except (ValueError, ArithmeticError) as error:
        return _failure(started, "calculate_percentage_change", error, "start_value=100, end_value=115")
    return _success(
        started, "变化率",
        f"起始值 {start_value}；结束值 {end_value}；变化量 {change}；变化率 {percentage}%",
        {"start_value": start_value, "end_value": end_value, "change": change, "percentage_change": percentage},
        "公式：(结束值 - 起始值) / 起始值 × 100%；两项输入须使用同一单位。"
        "输出已乘以 100，单位是 %，不是百分点；起始值为负时也按该公式计算。",
    )
