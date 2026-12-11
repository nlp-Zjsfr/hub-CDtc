"""MCP 客户端：连远端 server，把它的工具接进同一个 ToolRegistry。

真实现走流式 HTTP；Stub 实现不联网，供评测做确定性故障注入。两者接口一致。
"""

import asyncio
import threading

from .registry import ToolSpec

PREFIX = "mcp__{server}__"


class MCPUnavailable(RuntimeError):
    """连接失败、超时、server 5xx —— registry 会归类为 tool_unavailable。"""


def _to_text(result) -> dict:
    parts = []
    for block in getattr(result, "content", []) or []:
        text = getattr(block, "text", None)
        if text is not None:
            parts.append(text)
    return {"text": "\n".join(parts)}


class MCPClient:
    def __init__(self, url, server="deepwiki", timeout=40.0):
        self.url = url
        self.server = server
        self.timeout = timeout
        self._loop = None
        self._thread = None
        self._session = None
        self._ready = threading.Event()
        self._stop = None
        self._error = None
        self._tool_specs = []

    # ---------- 生命周期 ----------

    def start(self, wait=30.0):
        self._thread = threading.Thread(target=self._run, name=f"mcp-{self.server}", daemon=True)
        self._thread.start()
        if not self._ready.wait(wait):
            raise MCPUnavailable(f"MCP server {self.server} 在 {wait:.0f}s 内没有就绪：{self._error}")
        if self._error:
            raise MCPUnavailable(str(self._error))
        return self

    def _run(self):
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._main())
        except BaseException as e:                       # 线程内的失败要能传回 start()
            self._error = f"{type(e).__name__}: {e}"
            self._ready.set()
        finally:
            try:
                self._loop.run_until_complete(self._loop.shutdown_asyncgens())
            finally:
                self._loop.close()

    async def _main(self):
        from mcp import ClientSession
        from mcp.client.streamable_http import streamable_http_client

        stop = asyncio.Event()
        self._stop = stop
        try:
            async with streamable_http_client(self.url) as streams:
                read, write = streams[0], streams[1]
                async with ClientSession(read, write) as session:
                    self._session = session
                    await asyncio.wait_for(session.initialize(), self.timeout)
                    listed = await asyncio.wait_for(session.list_tools(), self.timeout)
                    self._tool_specs = [self._spec(t) for t in listed.tools]
                    self._ready.set()
                    await stop.wait()
        except Exception as e:
            self._error = f"{type(e).__name__}: {e}"
            self._ready.set()
            raise

    def close(self):
        if self._loop and self._stop and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._stop.set)
        if self._thread:
            self._thread.join(timeout=5)

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.close()

    # ---------- 工具 ----------

    def _spec(self, tool) -> ToolSpec:
        return ToolSpec(
            name=PREFIX.format(server=self.server) + tool.name,
            description=tool.description or "",
            input_schema=tool.input_schema or {"type": "object", "properties": {}},
            source=f"mcp:{self.server}",
            handler=lambda args, _n=tool.name: self.call(_n, args),
        )

    def tool_specs(self):
        return list(self._tool_specs)

    def call(self, tool_name, arguments) -> dict:
        if self._session is None:
            raise MCPUnavailable("MCP 会话未建立")
        if self._loop is None or self._loop.is_closed():
            raise MCPUnavailable("MCP 事件循环已关闭")
        future = asyncio.run_coroutine_threadsafe(self._call(tool_name, arguments), self._loop)
        try:
            return future.result(timeout=self.timeout)
        except TimeoutError as e:
            future.cancel()
            raise MCPUnavailable(f"调用 {tool_name} 超时（>{self.timeout:.0f}s）") from e

    async def _call(self, tool_name, arguments):
        result = await asyncio.wait_for(
            self._session.call_tool(tool_name, arguments), self.timeout
        )
        payload = _to_text(result)
        if getattr(result, "is_error", False):
            raise RuntimeError(f"{tool_name} 返回错误：{payload['text'][:300]}")
        return payload


class StubMCPClient:
    """离线桩：fixtures 决定每个工具的返回或故障。

    fixtures = {"read_wiki_contents": {"status": 404, "body": "..."} }
    status 2xx -> 返回 body；其余 -> 抛 MCPUnavailable（或按 delay 超时）。
    """

    def __init__(self, fixtures=None, server="deepwiki", tool_defs=None):
        self.fixtures = fixtures or {}
        self.server = server
        self.tool_defs = tool_defs or DEEPWIKI_TOOLS
        self.calls = []

    def start(self, wait=0):
        return self

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def tool_specs(self):
        return [
            ToolSpec(
                name=PREFIX.format(server=self.server) + t["name"],
                description=t["description"],
                input_schema=t["input_schema"],
                source=f"mcp:{self.server}",
                handler=lambda args, _n=t["name"]: self.call(_n, args),
            )
            for t in self.tool_defs
        ]

    def call(self, tool_name, arguments) -> dict:
        self.calls.append({"tool": tool_name, "arguments": arguments})
        fx = self.fixtures.get(tool_name, {"status": 200, "body": ""})
        if fx.get("delay"):
            raise MCPUnavailable(f"调用 {tool_name} 超时（>{fx['delay']}s）")
        status = fx.get("status", 200)
        if not (200 <= status < 300):
            raise MCPUnavailable(f"{tool_name} HTTP {status}: {fx.get('body', '')}")
        return {"text": self._body_for(fx, arguments)}

    @staticmethod
    def _body_for(fixture, arguments):
        """by_argument：按参数里出现的子串返回不同正文，模拟不同仓库的文档。"""
        table = fixture.get("by_argument")
        if not table:
            return fixture.get("body", "")
        haystack = " ".join(str(v) for v in (arguments or {}).values()).lower()
        for needle, text in table.items():
            if needle.lower() in haystack:
                return text
        return fixture.get("body", "")


DEEPWIKI_TOOLS = [
    {
        "name": "ask_wiki_question",
        "description": "Ask any question about a GitHub repository's codebase and get an AI-powered answer grounded in its DeepWiki.",
        "input_schema": {
            "type": "object",
            "properties": {
                "repoName": {"type": ["string", "array"], "description": "GitHub repository or list of repositories (max 10) in owner/repo format."},
                "question": {"type": "string", "description": "The question to ask about the repository."},
            },
            "required": ["repoName", "question"],
        },
    },
    {
        "name": "read_wiki_contents",
        "description": "View documentation about a GitHub repository.",
        "input_schema": {
            "type": "object",
            "properties": {"repoName": {"type": "string", "description": "GitHub repository in owner/repo format."}},
            "required": ["repoName"],
        },
    },
    {
        "name": "read_wiki_structure",
        "description": "Get a list of documentation topics for a GitHub repository.",
        "input_schema": {
            "type": "object",
            "properties": {"repoName": {"type": "string", "description": "GitHub repository in owner/repo format."}},
            "required": ["repoName"],
        },
    },
]
