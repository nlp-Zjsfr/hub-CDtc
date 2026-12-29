#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Offline proof that multiple subagent tool_calls in one turn run concurrently."""

from __future__ import annotations

import json
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.react_agent import build_main_agent, load_knowledge_tool  # noqa: E402


@dataclass
class FakeFunction:
    name: str
    arguments: str


@dataclass
class FakeToolCall:
    id: str
    function: FakeFunction
    type: str = "function"


@dataclass
class FakeMessage:
    content: str = ""
    tool_calls: list | None = None
    reasoning_content: str = ""


@dataclass
class FakeChoice:
    message: FakeMessage


@dataclass
class FakeUsage:
    prompt_tokens: int = 10
    completion_tokens: int = 5


@dataclass
class FakeResponse:
    choices: list
    usage: FakeUsage


class ParallelFakeLLM:
    model = "fake-parallel-model"

    def __init__(self):
        self._lock = threading.Lock()
        self.main_calls = 0
        self.child_calls = 0
        # If the three children are run one after another, the first child
        # waits here until timeout and the test fails.
        self.child_barrier = threading.Barrier(3)

    def chat(self, messages, tools=None):
        names = [
            tool.get("function", {}).get("name", "")
            for tool in (tools or [])
        ]
        if "subagent" in names:
            with self._lock:
                self.main_calls += 1
                call_number = self.main_calls
            if call_number == 1:
                calls = [
                    FakeToolCall(
                        id=f"call-{number}",
                        function=FakeFunction(
                            name="subagent",
                            arguments=json.dumps({
                                "task": f"fake child task {number}",
                                "label": f"fake-{number}",
                            }),
                        ),
                    )
                    for number in range(1, 4)
                ]
                return FakeResponse(
                    choices=[FakeChoice(FakeMessage(content="", tool_calls=calls))],
                    usage=FakeUsage(),
                )
            return FakeResponse(
                choices=[FakeChoice(FakeMessage(content="PARALLEL FINAL"))],
                usage=FakeUsage(),
            )

        with self._lock:
            self.child_calls += 1
        try:
            self.child_barrier.wait(timeout=5)
        except threading.BrokenBarrierError as exc:
            raise RuntimeError("subagents were not executed concurrently") from exc
        return FakeResponse(
            choices=[FakeChoice(FakeMessage(content="CHILD FINAL"))],
            usage=FakeUsage(),
        )


def main() -> int:
    fake = ParallelFakeLLM()
    agent = build_main_agent(
        llm=fake,
        knowledge_module=load_knowledge_tool(),
        max_subagents=3,
        max_steps=5,
        auto_retrieve=False,
    )
    started = time.time()
    result = agent.run("请并行派三个子agent。")
    elapsed = time.time() - started

    subagent_results = [
        event["data"]["result"]
        for event in agent.trace
        if event.get("type") == "tool_result"
        and (event.get("data") or {}).get("tool") == "subagent"
    ]
    assert result.answer == "PARALLEL FINAL", result.answer
    assert fake.main_calls == 2, fake.main_calls
    assert fake.child_calls == 3, fake.child_calls
    assert len(subagent_results) == 3, subagent_results
    assert all(item["ok"] for item in subagent_results), subagent_results
    assert all(item["tools"] == ["parse_pptx"] for item in subagent_results)
    assert all(item["can_spawn_subagent"] is False for item in subagent_results)
    assert agent.provider.by_name["subagent"].runner.used == 3
    assert elapsed < 4.0, elapsed
    print(f"OK: 3 subagents ran concurrently; total={elapsed:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

