"""
Function Call 模式：把工具 schema 直接交给模型，由模型返回结构化的 tool_calls。

三种接法里路径最短：模型 → 进程内函数，没有子进程、没有协议层。
优点：快，且参数受 schema 约束、结构化；
代价：工具清单必须写进每次请求，工具一多就吃满上下文。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from harness.agent import Emit, run_agent  # noqa: E402
from tools import registry  # noqa: E402


class FunctionCallProvider:
    name = "function_call"

    def openai_tools(self) -> list[dict]:
        # 必须返回完整的 function-calling schema（带 type/function 外层），
        # 不能返回前端用的精简视图——那样服务端会报 "tools.0.function: Field required"。
        return registry.get_python_schema()

    async def call(self, tool_name: str, args: dict) -> dict:
        return registry.dispatch(tool_name, args)


async def run(question: str, emit: Emit | None = None, max_steps: int = 8):
    return await run_agent(question, FunctionCallProvider(), max_steps=max_steps, emit=emit)
