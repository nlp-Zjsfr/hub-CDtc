"""计算器工具：只解释允许的算术节点，不执行 Python 代码。"""

import ast
from decimal import Decimal, DecimalException, localcontext
import operator

MAX_EXPRESSION_LENGTH = 200
MAX_NODES = 64
MAX_EXPONENT = 100
BINARY_OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub,
                    ast.Mult: operator.mul, ast.Div: operator.truediv}

CALCULATOR_TOOL = {
    "type": "function",
    "function": {
        "name": "calculate",
        "description": "计算算术表达式。支持加减乘除、括号、负数、小数和整数幂 **；返回计算结果字符串。",
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {"type": "string", "description": "算术表达式，例如 (18 + 25) * 3 或 2 ** 3"}
            },
            "required": ["expression"],
            "additionalProperties": False,
        },
    },
}


class CalculationError(ValueError):
    """可反馈给模型、让模型修正参数的计算错误。"""


def calculate(expression):
    """使用 Decimal 的 28 位有效数字精度，返回可直接放入 JSON 的字符串。"""
    if not isinstance(expression, str) or not expression.strip():
        raise CalculationError("expression 必须是非空字符串")
    expression = expression.strip()
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise CalculationError(f"表达式不能超过 {MAX_EXPRESSION_LENGTH} 个字符")
    try:
        tree = ast.parse(expression, mode="eval")
    except (SyntaxError, RecursionError) as error:
        raise CalculationError("表达式语法错误，请使用英文括号及 + - * / **") from error
    if sum(1 for _ in ast.walk(tree)) > MAX_NODES:
        raise CalculationError("表达式过于复杂，请分步计算")

    def checked(value):
        if not value.is_finite() or (value and not -100 <= value.adjusted() <= 100):
            raise CalculationError("数值超出支持范围（十进制指数 -100 到 100）")
        return value

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            # 使用原始数字文本，避免先转 float 导致 0.1 + 0.2 的精度误差。
            literal = ast.get_source_segment(expression, node)
            return checked(Decimal(literal))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand)
            return checked(value if isinstance(node.op, ast.UAdd) else -value)
        if isinstance(node, ast.BinOp):
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Pow):
                if right != right.to_integral_value() or abs(right) > MAX_EXPONENT:
                    raise CalculationError(f"幂指数必须是绝对值不超过 {MAX_EXPONENT} 的整数")
                if left == 0 and right <= 0:
                    raise CalculationError("0 的非正整数次幂无定义")
                return checked(left ** int(right))
            operation = BINARY_OPERATORS.get(type(node.op))
            if operation is not None:
                if isinstance(node.op, ast.Div) and right == 0:
                    raise CalculationError("除数不能为 0")
                return checked(operation(left, right))
        raise CalculationError("只允许数字、括号和 + - * / ** 运算，不允许变量或函数调用")

    try:
        with localcontext() as context:
            context.prec, context.Emax, context.Emin = 28, 100, -100
            result = checked(+visit(tree.body))
    except DecimalException as error:
        raise CalculationError("数值超出范围或运算无定义") from error
    if result == 0:
        return "0"
    text = format(result, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text
