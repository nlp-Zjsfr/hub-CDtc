"""固定的离线协议演示。它不是大模型，不用于替代真实 API 验证。"""

import json

DEMO_QUESTION = "先分别计算 18 + 25 和 7 * 8，再计算这两个结果的乘积。"


def tool_call(call_id, expression):
    return {"id": call_id, "type": "function", "function": {
        "name": "calculate", "arguments": json.dumps({"expression": expression}, ensure_ascii=False)}}


class DemoClient:
    def complete(self, messages):
        results = [json.loads(message["content"]) for message in messages if message["role"] == "tool"]
        if not results:
            return {"role": "assistant", "content": None, "tool_calls": [
                tool_call("demo_add", "18 + 25"), tool_call("demo_multiply", "7 * 8")]}
        if len(results) == 2:
            expression = f"{results[0]['result']} * {results[1]['result']}"
            return {"role": "assistant", "content": None,
                    "tool_calls": [tool_call("demo_final", expression)]}
        return {"role": "assistant", "content": (
            f"18 + 25 = {results[0]['result']}，7 × 8 = {results[1]['result']}，"
            f"两个结果的乘积是 {results[2]['result']}。")}
