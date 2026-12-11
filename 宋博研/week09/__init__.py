"""week09 ReAct agent：本地句对匹配工具 + DeepWiki MCP，仅循环与工具调用。"""

from .factory import build_agent, build_registry
from .mcp_client import MCPClient, StubMCPClient, DEEPWIKI_TOOLS
from .react import ReActAgent
from .registry import ToolRegistry, ToolSpec
from .trace import Trace

__all__ = [
    "build_agent", "build_registry", "MCPClient", "StubMCPClient", "DEEPWIKI_TOOLS",
    "ReActAgent", "ToolRegistry", "ToolSpec", "Trace",
]
