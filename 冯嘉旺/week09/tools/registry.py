"""三种调用方式共用的工具定义和分发。"""
from .investment import calculate_investment_return

TOOL_SPECS = [{'type': 'function',
  'function': {'name': 'calculate_investment_return',
               'description': '根据买入价、卖出价和股数计算投资净盈亏及收益率。缺少价格或股数时先向用户询问；未提供手续费时按零计算并说明。',
               'parameters': {'type': 'object',
                              'properties': {'buy_price': {'type': 'number',
                                                           'description': '买入单价（元），必须大于零'},
                                             'sell_price': {'type': 'number',
                                                            'description': '卖出或当前单价（元），不能为负'},
                                             'quantity': {'type': 'integer',
                                                          'description': '股数，正整数'},
                                             'buy_fee': {'type': 'number',
                                                         'description': '买入手续费（元），默认 0'},
                                             'sell_fee': {'type': 'number',
                                                          'description': '卖出手续费（元），默认 0'}},
                              'required': ['buy_price', 'sell_price', 'quantity']}}}]

def get_specs(names=None):
    return [s for s in TOOL_SPECS if not names or s["function"]["name"] in names]

def dispatch(name, args):
    if name != "calculate_investment_return":
        return {"ok": False, "content": f"没有名为 {name} 的工具", "error_type": "exec_error", "latency_ms": 0, "data": None}
    try:
        return calculate_investment_return(**args)
    except (TypeError, ValueError) as e:
        return {"ok": False, "content": f"参数不匹配：{e}", "error_type": "exec_error", "latency_ms": 0, "data": None}
