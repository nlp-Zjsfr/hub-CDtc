"""
MCP 模式的 Agent：连上 server → list_tools 自动发现 → 与另两种模式共用同一个 ReAct 循环。

三种模式里只有这一步是异步的（MCP 的 stdio 客户端本身是 async 的），
所以对外同时暴露 run（同步，给命令行）与 run_async（异步）。
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
SERVER = PROJECT_ROOT / "modes" / "mcp" / "server.py"

sys.path.insert(0, str(PROJECT_ROOT))

from harness.agent import Emit, run_agent  # noqa: E402

# MCP 返回的纯文本里若带失败标记，用它还原 error_type
_ETYPE_RE = re.compile(r"\[(exec_error|empty|timeout)\]")


def _mcp_tools_to_openai(mcp_tools) -> list[dict]:
    """
    把 MCP 的 Tool 描述转成 OpenAI 的 tools 格式。

    这段正是「协议标准化」的价值：两边字段几乎一一对应，
    因为 MCP 的 inputSchema 本来就是 JSON Schema，和 function calling 同源。
    """
    out = []
    for t in mcp_tools:
        out.append({
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description or "",
                "parameters": t.inputSchema or {"type": "object", "properties": {}},
            },
        })
    return out


class McpProvider:
    name = "mcp"

    def __init__(self, session, tools: list[dict]):
        self._session = session
        self._tools = tools

    def openai_tools(self) -> list[dict]:
        return self._tools

    async def call(self, tool_name: str, args: dict) -> dict:
        # MCP 的响应体里没有耗时字段，这里自己掐表，
        # 否则「三种接法延迟对比」（进程内 < 子进程 < 跨进程协议）就无从做。
        import time as _time
        t0 = _time.perf_counter()
        elapsed = lambda: int((_time.perf_counter() - t0) * 1000)  # noqa: E731

        try:
            res = await self._session.call_tool(tool_name, args)
        except Exception as exc:  # noqa: BLE001 - 协议层异常：server 崩了、进程被杀
            return {"ok": False, "content": f"MCP 调用异常：{type(exc).__name__}: {exc}",
                    "error_type": "exec_error", "latency_ms": elapsed()}

        text = ""
        for block in getattr(res, "content", []) or []:
            if getattr(block, "type", "") == "text":
                text += block.text

        # 优先按 server 约定的 JSON 解析回来，拿回 ok / error_type
        try:
            payload = json.loads(text)
            if isinstance(payload, dict) and "content" in payload:
                return {
                    "ok": bool(payload.get("ok")),
                    "content": payload.get("content", ""),
                    "error_type": payload.get("error_type"),
                    "latency_ms": elapsed(),
                }
        except (json.JSONDecodeError, TypeError):
            pass

        # 退回纯文本：能看出失败标记就还原，看不出就按成功处理
        match = _ETYPE_RE.search(text)
        if getattr(res, "isError", False) or match:
            return {"ok": False, "content": text,
                    "error_type": match.group(1) if match else "exec_error",
                    "latency_ms": elapsed()}

        return {"ok": True, "content": text, "error_type": None, "latency_ms": elapsed()}


async def run_async(question: str, emit: Emit | None = None, max_steps: int = 8):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    # 必须把父进程环境整体传给子进程。
    # stdio_client 在 env=None 时用的是过滤后的安全子集，
    # TOOLS_MOCK / LLM_* 都不在里面——「离线模式」会静默失效。
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER)],
        env=dict(os.environ),
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            listed = await session.list_tools()
            tools = _mcp_tools_to_openai(listed.tools)
            return await run_agent(question, McpProvider(session, tools),
                                   max_steps=max_steps, emit=emit)


def run(question: str, emit: Emit | None = None, max_steps: int = 8):
    """同步入口：给命令行用。"""
    return asyncio.run(run_async(question, emit=emit, max_steps=max_steps))
