"""组装：本地工具 + MCP 工具 → 一个 registry + 一个 agent。"""

from .config import Settings
from .llm import ChatLLM
from .mcp_client import MCPClient
from .react import ReActAgent
from .registry import ToolRegistry
from .tool_local import SemanticMatchTool

DEEPWIKI_URL = "https://mcp.deepwiki.com/mcp"


def build_registry(mcp_client=None):
    """mcp_client 为 None 时只挂本地工具。"""
    registry = ToolRegistry()
    registry.register(SemanticMatchTool().spec())
    if mcp_client is not None:
        registry.register_all(mcp_client.tool_specs())
    return registry


def build_agent(settings=None, mcp_client=None, verbose=False, llm=None):
    settings = settings or Settings.load()
    registry = build_registry(mcp_client)
    return ReActAgent(llm or ChatLLM(settings), registry,
                      max_steps=settings.max_steps, verbose=verbose)
