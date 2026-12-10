"""为 Function Calling 提供确定性的算术工具。"""

import ast
import operator
import re
from decimal import Context, Decimal, DecimalException, DivisionByZero, localcontext


TOOL_NAME = "calculate"
MAX_EXPRESSION_LENGTH = 256

# 这份 JSON Schema 会随模型请求发送。description 帮模型判断何时调用，
# parameters 告诉它 arguments 应是一个对象，且只包含必填的字符串 expression。
TOOL_SPEC = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": "计算四则运算表达式，适合折扣、百分比、均价、总价等问题。",
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "只填十进制算式，支持 + - * / 和括号。"
                    "把百分数改写成 (数字/100)，例如 199*(1-15/100)*3。",
                }
            },
            "required": ["expression"],
            "additionalProperties": False,
        },
    },
}

# AST 节点记录运算符类型。这里将允许的节点映射到实际运算函数。
# 括号的作用体现在子树结构中，例如 2*(3+4) 的右子树是 3+4。
BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
UNARY_OPERATORS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _evaluate(node: ast.AST, expression: str) -> Decimal:
    # 从根节点往下递归。遇到数字就返回值，遇到运算就先求子树的值。
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        # 用节点的起止列取回原始文本。Decimal("0.1") 能精确表示十进制 0.1。
        literal = expression[node.col_offset : node.end_col_offset]
        return Decimal(literal)
    if isinstance(node, ast.BinOp) and type(node.op) in BINARY_OPERATORS:
        operation = BINARY_OPERATORS[type(node.op)]
        return operation(_evaluate(node.left, expression), _evaluate(node.right, expression))
    # 一元运算只作用于一个值，例如 -(2+3) 的负号。
    if isinstance(node, ast.UnaryOp) and type(node.op) in UNARY_OPERATORS:
        return UNARY_OPERATORS[type(node.op)](_evaluate(node.operand, expression))
    raise ValueError("只支持数字、四则运算和括号。")


def calculate(expression: str) -> str:
    # 先限制长度和字符，再由 AST 检查结构。例如 ** 的字符合法，但运算符没有注册。
    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise ValueError(f"表达式最多 {MAX_EXPRESSION_LENGTH} 个字符。")
    expression = expression.strip()
    if not re.fullmatch(r"[0-9.+*/() \t-]+", expression):
        raise ValueError("请传入只含十进制数字、四则运算符和括号的算式。")
    try:
        # mode="eval" 表示只解析一条表达式。ast.parse 只生成语法树。
        tree = ast.parse(expression, mode="eval")
        # 精度只在本次计算内生效。一元 + 也会应用该精度，覆盖只输入一个数字的情况。
        with localcontext(Context(prec=28)):
            value = +_evaluate(tree.body, expression)
    # 统一为 ValueError，调用方可以把这里的中文说明回填给模型。
    except SyntaxError:
        raise ValueError("算式格式错误，请检查数字、运算符及括号。") from None
    except (DivisionByZero, ZeroDivisionError):
        raise ValueError("除数不能为零。") from None
    except DecimalException:
        raise ValueError("算式无法进行十进制运算，请检查是否存在 0/0 等未定义运算。") from None

    # 结果转成可直接回填的十进制字符串。合并正负零，只去掉小数部分末尾多余的零。
    if not value:
        return "0"
    result = format(value, "f")
    return result.rstrip("0").rstrip(".") if "." in result else result
