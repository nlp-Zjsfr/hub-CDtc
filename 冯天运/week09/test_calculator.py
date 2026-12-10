import json
import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

from calculator import TOOL_SPEC, calculate
from main import DEFAULT_MODEL, MAX_TOOL_ROUNDS, execute_call, run_agent


def model_response(content=None, *calls):
    # 用简单对象模拟 SDK 的 response.choices[0].message，测试即可离线运行。
    # 每个 calls 元素包含一条调用的 ID 和原始 JSON 参数。
    tool_calls = [
        SimpleNamespace(id=call_id, function=SimpleNamespace(name="calculate", arguments=arguments))
        for call_id, arguments in calls
    ]
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class CalculatorTest(unittest.TestCase):
    def test_arithmetic(self):
        # 表中的每一行都是一组算式和结果。subTest 会为失败项显示对应算式。
        for expression, expected in (
            ("199*(1-15/100)*3", "507.45"),
            ("0.1+0.2", "0.3"),
            ("2+3*4", "14"),
            ("-(2+3)*4", "-20"),
            ("1/3", "0.3333333333333333333333333333"),
            ("100/2", "50"),
        ):
            with self.subTest(expression=expression):
                self.assertEqual(calculate(expression), expected)

    def test_invalid_expressions(self):
        # 验证算术错误、语法错误和超出工具范围的表达式都按约定抛出 ValueError。
        for expression in ("1/0", "0/0", "(1+2", "2**3", "4//2", "[1]", "abs(-1)", "1" * 257):
            with self.subTest(expression=expression), self.assertRaises(ValueError):
                calculate(expression)

    def test_tool_argument_validation(self):
        # 从调用入口验证工具名、JSON 格式、字段类型和额外字段的校验规则。
        for name, arguments in (
            ("unknown", "{}"),
            ("calculate", "{"),
            ("calculate", '["1+1"]'),
            ("calculate", '{"expression":3}'),
            ("calculate", '{"expression":"1+1","extra":true}'),
        ):
            with self.subTest(name=name, arguments=arguments):
                self.assertFalse(execute_call(name, arguments)["ok"])


class AgentTest(unittest.TestCase):
    def test_assistant_calls_and_tool_observations_are_sent_back_in_order(self):
        requests = []
        # 模拟三轮响应，依次返回一批含坏参数的调用、补充调用和最终回答。
        responses = iter([
            model_response(None, ("call_1", '{"expression":"199*0.85*3"}'), ("call_2", "{")),
            model_response(None, ("call_3", '{"expression":"199*3"}')),
            model_response("折后 507.45 元，原价 597 元。"),
        ])

        def complete(**request):
            # 复制请求以保留当轮历史。Agent 会继续向同一个 messages 列表追加消息。
            requests.append(deepcopy(request))
            return next(responses)

        client = Mock()
        client.chat.completions.create.side_effect = complete
        trace = Mock()
        answer = run_agent(client, DEFAULT_MODEL, "折后总价和原价各是多少？", trace=trace)
        self.assertEqual(answer, "折后 507.45 元，原价 597 元。")
        self.assertEqual(requests[0]["tools"], [TOOL_SPEC])
        self.assertEqual(requests[0]["tool_choice"], "auto")
        self.assertIn("<tool_call>", requests[0]["messages"][0]["content"])
        # 第二轮请求应先包含上一轮的 assistant 调用，再包含两条按 ID 配对的 tool 回包。
        assistant, first, second = requests[1]["messages"][-3:]
        self.assertEqual([call["id"] for call in assistant["tool_calls"]], ["call_1", "call_2"])
        self.assertEqual((first["role"], first["tool_call_id"]), ("tool", "call_1"))
        self.assertEqual(json.loads(first["content"])["result"], "507.45")
        self.assertEqual(second["tool_call_id"], "call_2")
        self.assertFalse(json.loads(second["content"])["ok"])
        last = requests[2]["messages"][-1]
        self.assertEqual(last["tool_call_id"], "call_3")
        self.assertEqual(json.loads(last["content"])["result"], "597")
        # 三次调用分别记录请求和结果，因此预期共六条轨迹。
        self.assertEqual(trace.call_count, 6)

    def test_round_limit_leaves_a_final_request_without_tools(self):
        # 模拟模型一直请求除零。用完工具轮次后，最后一次请求只用于总结。
        client = Mock()
        call = model_response(None, ("call_1", '{"expression":"1/0"}'))
        create = client.chat.completions.create
        create.side_effect = [call] * MAX_TOOL_ROUNDS + [model_response("除数不能为零。")]
        self.assertEqual(run_agent(client, "test-model", "1 除以 0", trace=Mock()), "除数不能为零。")
        self.assertEqual(create.call_count, MAX_TOOL_ROUNDS + 1)
        self.assertNotIn("tools", create.call_args.kwargs)

    def test_qwen_text_call_is_returned_as_a_paired_tool_message(self):
        # 正文里的调用对象应转成带 ID 的 assistant 请求，再用同一个 ID 回填结果。
        client = Mock()
        call_content = '{"name":"calculate","arguments":{"expression":"0.1+0.2"}}'
        create = client.chat.completions.create
        create.side_effect = [model_response(call_content + "\n\n预写答案"), model_response("等于 0.3。")]
        self.assertEqual(run_agent(client, DEFAULT_MODEL, "0.1 加 0.2", trace=Mock()), "等于 0.3。")
        assistant, observation = create.call_args.kwargs["messages"][-2:]
        self.assertEqual(assistant["content"], "")
        self.assertEqual(assistant["tool_calls"][0]["id"], observation["tool_call_id"])
        self.assertEqual(json.loads(observation["content"])["result"], "0.3")

        # 其他模型的同一段文本应直接成为回答。
        create.reset_mock()
        create.side_effect = [model_response(call_content)]
        self.assertEqual(run_agent(client, "test-model", "输出 JSON", trace=Mock()), call_content)
        create.assert_called_once()


if __name__ == "__main__":
    unittest.main()
