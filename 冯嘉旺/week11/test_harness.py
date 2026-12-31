import json
import unittest
from unittest.mock import patch

import harness


class HarnessTests(unittest.TestCase):
    def test_reference_requires_loaded_skill_and_stays_in_references(self):
        agent = harness.SkillHarness()
        args = {"name": "company-news-brief", "path": "references/source_rules.md"}
        self.assertIn("error", agent.execute("read_skill_reference", args))
        self.assertIn("content", agent.execute("load_skill", {"name": args["name"]}))
        self.assertIn("content", agent.execute("read_skill_reference", args))
        self.assertIn(
            "error",
            agent.execute(
                "read_skill_reference", {"name": args["name"], "path": "../harness.py"}
            ),
        )

    def test_model_can_load_skill_and_use_search_results(self):
        responses = iter(
            [
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "skill",
                                        "type": "function",
                                        "function": {
                                            "name": "load_skill",
                                            "arguments": '{"name":"company-news-brief"}',
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                },
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "search",
                                        "type": "function",
                                        "function": {
                                            "name": "web_search",
                                            "arguments": '{"query":"example"}',
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                },
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "来源：https://example.org",
                            }
                        }
                    ]
                },
            ]
        )
        seen_messages = []

        def fake_request(url, payload):
            if url.endswith("/tools/search"):
                return {
                    "results": [
                        {
                            "title": "Example",
                            "url": "https://example.org",
                            "summary": "Fact",
                        }
                    ]
                }
            seen_messages.append(
                json.loads(json.dumps(payload["messages"], ensure_ascii=False))
            )
            return next(responses)

        with patch("harness.request_json", side_effect=fake_request), patch(
            "builtins.print"
        ):
            answer = harness.SkillHarness().run("公司新闻")
        self.assertIn("https://example.org", answer)
        self.assertNotIn("# 公司新闻简报", seen_messages[0][0]["content"])
        self.assertIn("# 公司新闻简报", seen_messages[1][-1]["content"])
        self.assertIn("https://example.org", seen_messages[2][-1]["content"])


if __name__ == "__main__":
    unittest.main()
