import json
import threading
import unittest
from unittest.mock import patch

import harness


class HarnessTests(unittest.TestCase):
    def test_dispatch_runs_independent_agents_concurrently(self):
        barrier = threading.Barrier(2, timeout=3)
        seen = []

        def fake_run(worker):
            seen.append((worker.role, worker.task))
            barrier.wait()
            return {
                "agent_id": worker.agent_id,
                "role": worker.role,
                "ok": True,
                "summary": worker.task,
                "sources": [],
            }

        tasks = [
            {"role": "news_researcher", "task": "news task"},
            {"role": "risk_researcher", "task": "risk task"},
        ]
        with patch.object(harness.SubAgent, "run", fake_run), patch("harness.log"):
            result = harness.Harness().dispatch({"tasks": tasks})
        self.assertEqual(len(result["results"]), 2)
        self.assertTrue(all(x["ok"] for x in result["results"]))
        self.assertCountEqual(seen, [(t["role"], t["task"]) for t in tasks])

    def test_subagent_uses_own_context_and_returns_evidence(self):
        observed = []

        def fake_chat(messages, tools, final=False):
            observed.append(json.loads(json.dumps(messages)))
            if len(observed) == 1:
                return {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "search-1",
                            "type": "function",
                            "function": {
                                "name": "web_search",
                                "arguments": '{"query":"news"}',
                            },
                        }
                    ],
                }
            self.assertTrue(final)
            return {"role": "assistant", "content": "Summary https://example.org"}

        sources = [
            {"title": "Example", "url": "https://example.org", "summary": "Fact"}
        ]
        with patch("harness.chat", side_effect=fake_chat), patch(
            "harness.search", return_value=sources
        ), patch("harness.log"):
            result = harness.SubAgent("news_researcher", "isolated task", 1).run()
        self.assertTrue(result["ok"])
        self.assertEqual(observed[0][1]["content"], "isolated task")
        self.assertIn("https://example.org", observed[1][-2]["content"])
        self.assertEqual(result["sources"], sources)

    def test_main_dispatches_and_receives_subagent_result(self):
        calls = []

        def fake_chat(messages, tools, final=False):
            calls.append(json.loads(json.dumps(messages)))
            if len(calls) == 1:
                return {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "dispatch",
                            "type": "function",
                            "function": {
                                "name": "dispatch_subagents",
                                "arguments": json.dumps(
                                    {
                                        "tasks": [
                                            {"role": "news_researcher", "task": "news"}
                                        ]
                                    }
                                ),
                            },
                        }
                    ],
                }
            self.assertEqual(messages[-1]["tool_call_id"], "dispatch")
            self.assertIn("https://example.org", messages[-1]["content"])
            return {"role": "assistant", "content": "answer https://example.org"}

        result = {
            "agent_id": 1,
            "role": "news_researcher",
            "ok": True,
            "summary": "news",
            "sources": [{"url": "https://example.org"}],
        }
        with patch("harness.chat", side_effect=fake_chat), patch.object(
            harness.SubAgent, "run", return_value=result
        ), patch("harness.log"):
            answer = harness.Harness().run("question")
        self.assertIn("https://example.org", answer)

    def test_rejects_bad_or_excess_tasks(self):
        agent = harness.Harness()
        self.assertIn("error", agent.dispatch({"tasks": [{"role": [], "task": "x"}]}))
        self.assertIn("error", agent.dispatch({"tasks": []}))
        agent.agent_count = harness.MAX_AGENTS
        self.assertIn(
            "error",
            agent.dispatch({"tasks": [{"role": "news_researcher", "task": "x"}]}),
        )

    def test_default_thirty_day_window_includes_today(self):
        class FixedDate(harness.datetime.date):
            @classmethod
            def today(cls):
                return cls(2026, 12, 31)

        captured = []

        def fake_chat(messages, tools, final=False):
            captured.append(messages[0]["content"])
            return {"role": "assistant", "content": "ok"}

        with patch.object(harness.datetime, "date", FixedDate), patch(
            "harness.chat", fake_chat
        ):
            self.assertEqual(harness.Harness().run("test"), "ok")
        self.assertIn("2026-12-02 至 2026-12-31", captured[0])

    def test_worker_failure_does_not_discard_other_results(self):
        def fake_run(worker):
            if worker.role == "news_researcher":
                raise RuntimeError("test failure")
            return {"role": worker.role, "ok": True, "summary": "ok", "sources": []}

        tasks = [
            {"role": "news_researcher", "task": "a"},
            {"role": "risk_researcher", "task": "b"},
        ]
        with patch.object(harness.SubAgent, "run", fake_run), patch("harness.log"):
            results = harness.Harness().dispatch({"tasks": tasks})["results"]
        self.assertFalse(results[0]["ok"])
        self.assertTrue(results[1]["ok"])


if __name__ == "__main__":
    unittest.main()
