#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Offline checks for the subagent budget/tool boundary.

No DeepSeek API call is made here: FakeLLM returns a final answer immediately.
The live three-subagent test is run separately via agent/react_agent.py.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.react_agent import (  # noqa: E402
    SubagentRunner,
    SubagentToolProvider,
    build_main_agent,
    load_knowledge_tool,
)
from tools.pptx_parser import PptxParseProvider  # noqa: E402


@dataclass
class FakeMessage:
    content: str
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


class FakeLLM:
    model = "fake-model"

    def __init__(self):
        self.seen_tools: list[list[str]] = []

    def chat(self, messages, tools=None):
        self.seen_tools.append([
            tool.get("function", {}).get("name", "")
            for tool in (tools or [])
        ])
        return FakeResponse(
            choices=[FakeChoice(FakeMessage(content="FAKE FINAL ANSWER"))],
            usage=FakeUsage(),
        )


def main() -> int:
    # 1) The child tool list excludes subagent by construction.
    fake = FakeLLM()
    runner = SubagentRunner(
        llm=fake,
        base_providers=[PptxParseProvider()],
        max_children=3,
        max_depth=1,
        child_max_steps=2,
    )
    results = [runner.spawn(f"fake child task {i}") for i in range(1, 5)]
    assert all(result["ok"] for result in results[:3]), results[:3]
    assert results[3]["ok"] is False, results[3]
    assert "上限" in results[3]["error"], results[3]
    assert runner.used == 3 and runner.remaining == 0
    assert all(result["tools"] == ["parse_pptx"] for result in results[:3])
    assert all(result["can_spawn_subagent"] is False for result in results[:3])
    assert all(result["depth"] == 1 and result["max_depth"] == 1 for result in results[:3])
    assert all(tools == ["parse_pptx"] for tools in fake.seen_tools), fake.seen_tools
    print("OK: 3 children accepted; 4th rejected; child tools =", results[0]["tools"])

    # 2) Main tool set changes with max_subagents.
    module = load_knowledge_tool()
    fake_main = FakeLLM()
    enabled = build_main_agent(
        llm=fake_main,
        knowledge_module=module,
        max_subagents=3,
        auto_retrieve=False,
    )
    disabled = build_main_agent(
        llm=fake_main,
        knowledge_module=module,
        max_subagents=0,
        auto_retrieve=False,
    )
    enabled_names = [tool["function"]["name"] for tool in enabled.provider.openai_tools()]
    disabled_names = [tool["function"]["name"] for tool in disabled.provider.openai_tools()]
    assert "subagent" in enabled_names, enabled_names
    assert "parse_pptx" in enabled_names, enabled_names
    assert "search_knowledge" in enabled_names, enabled_names
    assert "subagent" not in disabled_names, disabled_names
    subagent_provider = enabled.provider.by_name.get("subagent")
    assert isinstance(subagent_provider, SubagentToolProvider)
    print("OK: main tools with subagents =", enabled_names)
    print("OK: main tools with max_subagents=0 =", disabled_names)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

