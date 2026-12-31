"""
统一的 LLM 客户端：base_url / api_key / model 全走环境变量，
换服务商（DeepSeek 官方、vLLM、任意 OpenAI 兼容网关）不需要改一行代码。

环境变量：
  LLM_API_KEY   必填。也接受 DEEPSEEK_API_KEY 作为别名
  LLM_BASE_URL  默认 https://api.deepseek.com
  LLM_MODEL     默认 deepseek-v4-flash
"""

import os
from functools import lru_cache

from openai import OpenAI


class LLMConfigError(RuntimeError):
    """缺少配置时在启动阶段就抛出，避免调用栈深处出现难懂的 401。"""


@lru_cache(maxsize=1)
def get_client() -> OpenAI:
    api_key = os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise LLMConfigError("未配置 API Key，请设置 LLM_API_KEY 环境变量后重试。")
    return OpenAI(api_key=api_key, base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com"))


def chat(messages: list[dict], tools: list[dict] | None = None, temperature: float = 0.0):
    """单次对话调用，返回 (message, usage)。temperature=0 保证同一问题的轨迹可复现。"""
    kwargs = {
        "model": os.getenv("LLM_MODEL", "deepseek-v4-flash"),
        "messages": messages,
        "temperature": temperature,
    }
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"

    resp = get_client().chat.completions.create(**kwargs)
    usage = {
        "prompt": getattr(resp.usage, "prompt_tokens", 0) or 0,
        "completion": getattr(resp.usage, "completion_tokens", 0) or 0,
    }
    return resp.choices[0].message, usage
