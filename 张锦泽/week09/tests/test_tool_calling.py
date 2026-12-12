import contextlib
import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import threading
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from demo import DEMO_QUESTION, DemoClient, tool_call
from main import OpenAICompatibleClient, execute_tool, main, run_turn


class ScriptedClient:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.requests = []

    def complete(self, messages):
        self.requests.append(copy.deepcopy(messages))
        return next(self.responses)


def calls_message(*calls):
    return {"role": "assistant", "content": None, "tool_calls": list(calls)}


class ToolCallingTests(unittest.TestCase):
    def test_single_call_and_matching_call_id(self):
        client = ScriptedClient([calls_message(tool_call("call_a", "1 + 2")),
                                 {"role": "assistant", "content": "结果是 3。"}])
        answer, messages = run_turn(client, "1 加 2 等于多少？")
        self.assertEqual(answer, "结果是 3。")
        self.assertEqual([item["role"] for item in messages], ["system", "user", "assistant", "tool", "assistant"])
        returned = client.requests[1][-1]
        self.assertEqual(returned["tool_call_id"], "call_a")
        self.assertEqual(json.loads(returned["content"])["result"], "3")
        self.assertEqual(client.requests[1][-2]["tool_calls"][0]["id"], "call_a")

    def test_multiple_calls_and_dependent_round(self):
        answer, messages = run_turn(DemoClient(), DEMO_QUESTION)
        results = [json.loads(item["content"]) for item in messages if item["role"] == "tool"]
        self.assertEqual([item["result"] for item in results], ["43", "56", "2408"])
        self.assertEqual(results[-1]["expression"], "43 * 56")
        self.assertIn("2408", answer)

    def test_bad_arguments_are_returned_to_model_then_repaired(self):
        broken = tool_call("bad", "1 + 2")
        broken["function"]["arguments"] = "{not json"
        client = ScriptedClient([calls_message(broken), calls_message(tool_call("fixed", "2 + 3")),
                                 {"role": "assistant", "content": "结果是 5。"}])
        answer, messages = run_turn(client, "2 加 3")
        results = [json.loads(item["content"]) for item in messages if item["role"] == "tool"]
        self.assertFalse(results[0]["ok"])
        self.assertEqual(results[1]["result"], "5")
        self.assertEqual(answer, "结果是 5。")

    def test_tool_name_arguments_and_arithmetic_errors(self):
        for name, arguments in [("exec", '{"expression":"1+1"}'), ("calculate", "[]"),
                                ("calculate", '{"expression":"1+1","extra":true}'),
                                ("calculate", '{"expression":12}'),
                                ("calculate", '{"expression":"1/0"}'),
                                ("calculate", "[" * 1500 + "]" * 1500)]:
            with self.subTest(name=name, arguments=arguments[:50]):
                self.assertFalse(execute_tool(name, arguments)["ok"])

    def test_tool_round_limit(self):
        client = ScriptedClient([calls_message(tool_call(f"call_{i}", "1+1")) for i in range(3)])
        executed = []
        with self.assertRaisesRegex(RuntimeError, "轮数上限"):
            run_turn(client, "计算 1+1", max_tool_rounds=2,
                     trace=lambda *event: executed.append(event))
        self.assertEqual(len(executed), 2)
        self.assertEqual(len(client.requests), 3)

    def test_invalid_tool_call_envelopes(self):
        cases = [calls_message(tool_call("same", "1+1"), tool_call("same", "2+2")),
                 calls_message({"type": "function", "function": {}}),
                 {"role": "assistant", "content": "invalid", "tool_calls": {}},
                 calls_message(*[tool_call(str(i), "1+1") for i in range(9)])]
        for response in cases:
            with self.subTest(response=response), self.assertRaises(RuntimeError):
                run_turn(ScriptedClient([response]), "计算")

    def test_direct_reply_and_empty_reply(self):
        answer, _ = run_turn(ScriptedClient([{"content": "请提供需要计算的表达式。"}]), "你好")
        self.assertEqual(answer, "请提供需要计算的表达式。")
        with self.assertRaises(RuntimeError):
            run_turn(ScriptedClient([{"content": None}]), "你好")

    def test_history_preserved_and_failure_does_not_change_it(self):
        client = ScriptedClient([calls_message(tool_call("one", "1+2")), {"content": "3"},
                                 calls_message(tool_call("two", "3+2")), {"content": "5"}, {"content": None}])
        _, history = run_turn(client, "1 加 2")
        answer, history = run_turn(client, "再加 2", history=history)
        self.assertEqual(answer, "5")
        self.assertEqual([m["content"] for m in history if m["role"] == "user"], ["1 加 2", "再加 2"])
        before = copy.deepcopy(history)
        with self.assertRaises(RuntimeError):
            run_turn(client, "继续", history=history)
        self.assertEqual(history, before)

    def test_missing_config_and_demo_cli(self):
        output, errors = io.StringIO(), io.StringIO()
        with patch.dict("os.environ", {}, clear=True), contextlib.redirect_stderr(errors):
            self.assertEqual(main(["计算 1+1"]), 1)
        self.assertIn("OPENAI_API_KEY", errors.getvalue())
        with patch.dict("os.environ", {}, clear=True), contextlib.redirect_stdout(output):
            self.assertEqual(main(["--demo"]), 0)
        self.assertIn("预设示例", output.getvalue())
        self.assertIn("2408", output.getvalue())

    def test_http_request_response_end_to_end(self):
        """在本机真实发送 HTTP；只模拟远端模型，不访问外部服务。"""
        received = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                received.append((self.path, self.headers.get("Authorization"), payload))
                if len(received) == 1:
                    message = calls_message(tool_call("http_call", "(12 + 6) / 2"))
                else:
                    result = json.loads(payload["messages"][-1]["content"])
                    message = {"role": "assistant", "content": f"结果是 {result['result']}。"}
                response = json.dumps({"choices": [{"message": message, "finish_reason":
                                      "tool_calls" if len(received) == 1 else "stop"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(response)))
                self.end_headers()
                self.wfile.write(response)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            client = OpenAICompatibleClient("test-key", f"http://127.0.0.1:{server.server_port}/v1/", "test-model")
            # 排除本机代理配置对测试回环地址的影响。
            with patch.dict("os.environ", {"NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"}):
                answer, _ = run_turn(client, "请计算 (12 + 6) / 2")
            self.assertEqual(answer, "结果是 9。")
            self.assertEqual(len(received), 2)
            path, authorization, payload = received[0]
            self.assertEqual(path, "/v1/chat/completions")
            self.assertEqual(authorization, "Bearer test-key")
            self.assertEqual(payload["model"], "test-model")
            self.assertEqual(payload["tools"][0]["function"]["name"], "calculate")
            self.assertEqual(payload["tool_choice"], "auto")
            self.assertEqual(received[1][2]["messages"][-1]["tool_call_id"], "http_call")
        finally:
            server.shutdown()
            server.server_close()
            worker.join(timeout=2)

    def test_http_errors_and_invalid_responses(self):
        client = OpenAICompatibleClient("private-test-token", "https://example.invalid/v1", "test-model")
        with patch("main.request.urlopen", side_effect=HTTPError(client.url, 401, "private-test-token", {}, None)):
            with self.assertRaises(RuntimeError) as caught:
                client.complete([])
            self.assertIn("401", str(caught.exception))
            self.assertNotIn("private-test-token", str(caught.exception))
        with patch("main.request.urlopen", side_effect=TimeoutError):
            with self.assertRaisesRegex(RuntimeError, "超时"):
                client.complete([])
        for raw in (b"not json", b'{"choices":[]}', b'{"choices":[{"message":null}]}'):
            with self.subTest(raw=raw), patch("main.request.urlopen", return_value=io.BytesIO(raw)):
                with self.assertRaises(RuntimeError):
                    client.complete([])


if __name__ == "__main__":
    unittest.main()
