"""投资收益计算：金额按十进制计算，最终结果保留两位小数。"""
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP


def calculate_investment_return(buy_price, sell_price, quantity, buy_fee=0, sell_fee=0):
    try:
        values = [Decimal(str(v)) for v in (buy_price, sell_price, quantity, buy_fee, sell_fee)]
        if any(not v.is_finite() for v in values):
            raise ValueError
        buy, sell, shares, fee_in, fee_out = values
        if buy <= 0 or sell < 0 or shares <= 0 or shares != shares.to_integral_value() or fee_in < 0 or fee_out < 0:
            raise ValueError
    except (InvalidOperation, ValueError, TypeError):
        return {"ok": False, "content": "参数错误：买入价必须大于 0，卖出价和手续费不能为负数，股数必须是正整数；请检查后重试。", "error_type": "exec_error", "latency_ms": 0, "data": None}

    cost = buy * shares + fee_in
    proceeds = sell * shares - fee_out
    profit = proceeds - cost
    rate = profit / cost * 100
    fmt = lambda n: str(n.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    data = {"cost": fmt(cost), "proceeds": fmt(proceeds), "profit": fmt(profit), "return_percent": fmt(rate)}
    content = (f"【投资收益计算】买入总成本（含手续费）：{data['cost']} 元；"
               f"卖出净所得（扣手续费）：{data['proceeds']} 元；净盈亏：{data['profit']} 元；"
               f"收益率：{data['return_percent']}%。收益率以含买入手续费的总成本为分母。"
               f"买入手续费 {fmt(fee_in)} 元，卖出手续费 {fmt(fee_out)} 元；未提供的手续费按 0 元计算。"
               "根据用户提供的数据计算，不包含其他税费。")
    return {"ok": True, "content": content, "error_type": None, "latency_ms": 0, "data": data}
