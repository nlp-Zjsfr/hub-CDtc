"""工具注册表：把本地 function tool 和 MCP 工具统一成同一种形状。"""

import json
from dataclasses import dataclass
from typing import Any, Callable

import jsonschema


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_schema: dict
    source: str                                    # "local" | "mcp:deepwiki"
    handler: Callable[[dict], Any]

    def to_anthropic(self):
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }


class ToolRegistry:
    """注册 + 派发。派发永不抛异常：所有失败都变成结构化 Observation。"""

    def __init__(self, observation_limit=6000):
        self._tools: dict[str, ToolSpec] = {}
        self.observation_limit = observation_limit

    def register(self, spec: ToolSpec):
        if spec.name in self._tools:
            raise ValueError(f"工具名冲突：{spec.name}")
        self._tools[spec.name] = spec
        return spec

    def register_all(self, specs):
        for s in specs:
            self.register(s)

    def names(self):
        return list(self._tools)

    def specs(self):
        return list(self._tools.values())

    def anthropic_tools(self):
        return [s.to_anthropic() for s in self._tools.values()]

    def has(self, name):
        return name in self._tools

    def dispatch(self, name: str, arguments) -> dict:
        """返回 {"ok": bool, "tool": name, ...}；调用方的 LLM 只能靠这个 payload 判断成败。"""
        if not self.has(name):
            return {
                "ok": False, "tool": name, "error_code": "unknown_tool",
                "message": f"没有名为 {name} 的工具。可用工具：{', '.join(self.names())}",
            }
        args = _as_dict(arguments)
        if isinstance(args, str):
            return {
                "ok": False, "tool": name, "error_code": "invalid_arguments",
                "message": args,
            }

        spec = self._tools[name]
        try:
            jsonschema.validate(args, spec.input_schema)
        except jsonschema.ValidationError as e:
            path = ".".join(str(p) for p in e.absolute_path) or "<root>"
            return {
                "ok": False, "tool": name, "error_code": "invalid_arguments",
                "message": f"参数不合法（{path}）：{e.message}",
            }

        try:
            data = spec.handler(args)
        except (TimeoutError, ConnectionError) as e:
            return {
                "ok": False, "tool": name, "error_code": "tool_unavailable",
                "message": f"{type(e).__name__}: {e}",
            }
        except Exception as e:                       # handler 的任何异常都不允许炸穿循环
            return {
                "ok": False, "tool": name, "error_code": "tool_error",
                "message": f"{type(e).__name__}: {e}",
            }
        return {"ok": True, "tool": name, "data": data}

    def render(self, payload: dict) -> str:
        """给 LLM 看的字符串：超长截断，保住头尾之外的信息量。"""
        text = json.dumps(payload, ensure_ascii=False)
        limit = self.observation_limit
        if len(text) <= limit:
            return text
        head = int(limit * 0.8)
        tail = limit - head
        return text[:head] + f"…[truncated {len(text) - limit} chars]…" + text[-tail:]


def _as_dict(arguments):
    if isinstance(arguments, dict):
        return arguments
    if isinstance(arguments, (str, bytes)):
        try:
            parsed = json.loads(arguments)
        except json.JSONDecodeError as e:
            return f"工具参数不是合法 JSON：{e}"
        if not isinstance(parsed, dict):
            return f"工具参数必须是 JSON 对象，收到 {type(parsed).__name__}"
        return parsed
    return f"工具参数必须是 JSON 对象，收到 {type(arguments).__name__}"
