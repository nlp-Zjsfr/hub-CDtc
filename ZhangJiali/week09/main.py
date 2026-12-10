"""第 9 周工具调用练习：工具由我们实现，模型返回值用模拟数据代替。"""

from typing import Any


# 工具清单：名称、用途、参数说明。
# 实际接模型时，可按所用 API 的格式转换这份清单。
TOOL_SPECS = [
    {
        "name": "get_weather",
        "description": "查询指定城市的天气。用户询问某地天气时使用。",
        "parameters": {
            "city": "城市名称，例如：杭州",
        },
    },
    {
        "name": "add_numbers",
        "description": "计算两个数字的和。用户要求加法时使用。",
        "parameters": {
            "a": "第一个数字",
            "b": "第二个数字",
        },
    },
]


# 用固定数据代替真实天气服务，练习时无需联网。
WEATHER_DATA = {
    "杭州": {"temperature_c": 22, "condition": "多云"},
    "北京": {"temperature_c": 18, "condition": "晴"},
}


def get_weather(city: str) -> dict[str, Any]:
    """返回城市天气；没有记录时给出明确提示。"""
    weather = WEATHER_DATA.get(city)
    if weather is None:
        return {"ok": False, "error": f"暂时没有{city}的天气数据"}
    return {"ok": True, "city": city, **weather}


def add_numbers(a: float, b: float) -> dict[str, Any]:
    """计算两个数的和。"""
    return {"ok": True, "a": a, "b": b, "sum": a + b}


TOOL_FUNCTIONS = {
    "get_weather": get_weather,
    "add_numbers": add_numbers,
}


def dispatch_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """按工具名称执行函数，并把常见调用错误转换为结构化结果。"""
    function = TOOL_FUNCTIONS.get(name)
    if function is None:
        return {"ok": False, "error": f"未知工具：{name}"}

    try:
        return function(**arguments)
    except TypeError as error:
        return {"ok": False, "error": f"参数不正确：{error}"}


def mock_model_response() -> dict[str, Any]:
    """模拟模型决定调用天气工具。真实模型 API 调用可在这里接入。"""
    # TODO：接入模型时，在这里发送用户问题和 TOOL_SPECS。
    # 期待返回类似：{"tool_name": "get_weather", "arguments": {"city": "杭州"}}
    return {
        "tool_name": "get_weather",
        "arguments": {"city": "杭州"},
    }


def main() -> None:
    print("=== 提供给模型的工具 ===")
    for tool in TOOL_SPECS:
        print(f"- {tool['name']}: {tool['description']}")
        print(f"  参数：{tool['parameters']}")

    print("\n=== 模型返回的调用指令（模拟） ===")
    call = mock_model_response()
    print(call)

    print("\n=== 程序执行工具 ===")
    result = dispatch_tool(call["tool_name"], call["arguments"])
    print(result)

    print("\n=== 最终回答（模拟） ===")
    if result.get("ok"):
        print(
            f"{result['city']}今天{result['condition']}，"
            f"气温约 {result['temperature_c']} 摄氏度。"
        )
    else:
        print(f"工具没有查到结果：{result['error']}。")


if __name__ == "__main__":
    main()
