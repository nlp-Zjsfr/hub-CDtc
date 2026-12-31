"""
对话模型客户端（OpenAI 兼容）。

base_url / api_key / model 全走环境变量，换服务商不改代码。

环境变量：
  LLM_API_KEY   必填；也接受 DEEPSEEK_API_KEY
  LLM_BASE_URL  默认 https://api.deepseek.com
  LLM_MODEL     默认 deepseek-v4-flash
"""

from __future__ import annotations

import os
from functools import lru_cache

from openai import OpenAI


class LLMConfigError(RuntimeError):
    """缺配置时在启动阶段就报错，而不是等到调用时变成看不懂的 401。"""


@lru_cache(maxsize=1)
def get_client() -> OpenAI:
    api_key = os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise LLMConfigError(
            "没有配置 API Key。请设置 LLM_API_KEY（或 DEEPSEEK_API_KEY）后重试。"
        )
    return OpenAI(api_key=api_key, base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com"))


def get_model() -> str:
    return os.getenv("LLM_MODEL", "deepseek-v4-flash")


def chat(messages: list[dict], tools: list[dict] | None = None,
         temperature: float = 0.0, max_tokens: int = 2048):
    """一次对话调用，返回 (message, usage)。"""
    client = get_client()
    kwargs = {
        "model": get_model(),
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"
    resp = client.chat.completions.create(**kwargs)
    message = resp.choices[0].message
    usage = {
        "prompt": getattr(resp.usage, "prompt_tokens", 0) or 0,
        "completion": getattr(resp.usage, "completion_tokens", 0) or 0,
    }
    return message, usage
