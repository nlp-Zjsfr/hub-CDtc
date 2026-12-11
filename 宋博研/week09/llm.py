"""LLM 客户端：Anthropic Messages API，原生 tool use。

消息格式与 OpenAI 兼容接口不同：
  - 工具定义是 {"name", "description", "input_schema"}，不套 "function" 层
  - assistant 消息的 content 是 block 列表，tool_use 块原样回传
  - 工具结果作为 user 消息里的 tool_result 块
  - system 是顶层参数，不是 messages[0]
"""

import time

from .config import Settings


class LLMError(RuntimeError):
    pass


class ChatLLM:
    def __init__(self, settings=None):
        self.settings = settings or Settings.load()
        self._client = None

    @property
    def client(self):
        if self._client is None:
            from anthropic import Anthropic
            # 不传 api_key 时，SDK 依次读 ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN / 本地 profile
            kwargs = {"max_retries": 2, "timeout": self.settings.request_timeout}
            if self.settings.api_key:
                kwargs["api_key"] = self.settings.api_key
            self._client = Anthropic(**kwargs)
        return self._client

    def complete(self, messages, tools=None, system=None):
        """返回 {"text", "tool_calls", "content", "usage", "elapsed", "stop_reason"}。"""
        kwargs = {
            "model": self.settings.model,
            "max_tokens": self.settings.max_tokens,
            "messages": messages,
            "output_config": {"effort": self.settings.effort},
        }
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = tools
            # Opus 5.5 不接受强制 tool_choice，保持 auto
            kwargs["tool_choice"] = {"type": "auto"}

        started = time.time()
        last = None
        for attempt in range(3):
            try:
                resp = self.client.messages.create(**kwargs)
                break
            except Exception as e:
                last = e
                if attempt == 2:
                    raise LLMError(f"LLM 调用失败：{type(e).__name__}: {e}") from e
                time.sleep(1.5 * (attempt + 1))

        blocks = list(resp.content)
        text = "".join(b.text for b in blocks if getattr(b, "type", None) == "text")
        calls = [
            {"id": b.id, "name": b.name, "input": b.input}
            for b in blocks if getattr(b, "type", None) == "tool_use"
        ]
        usage = resp.usage
        stop_details = getattr(resp, "stop_details", None)
        return {
            "refusal_category": getattr(stop_details, "category", None) if stop_details else None,
            "text": text,
            "tool_calls": calls,
            "content": blocks,                      # 原样回传给 API，含 thinking 块
            "usage": {
                "prompt": getattr(usage, "input_tokens", 0),
                "completion": getattr(usage, "output_tokens", 0),
                "cache_read": getattr(usage, "cache_read_input_tokens", 0) or 0,
            },
            "elapsed": round(time.time() - started, 3),
            "stop_reason": resp.stop_reason,
        }
