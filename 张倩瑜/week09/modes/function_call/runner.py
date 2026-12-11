"""Function Call：schema 交给模型，进程内直接执行。"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from harness.react import Emit, run_agent
from tools import registry


class FunctionCallProvider:
    name = "function_call"

    def openai_tools(self) -> list[dict]:
        return registry.get_specs()

    async def call(self, tool_name: str, args: dict) -> dict:
        return registry.dispatch(tool_name, args)


async def run(question: str, emit: Emit | None = None, max_steps: int = 8):
    return await run_agent(question, FunctionCallProvider(), max_steps=max_steps, emit=emit)
