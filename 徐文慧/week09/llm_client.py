"""OpenAI 兼容客户端。Key / 地址 / 模型全部走环境变量，代码里不写死。"""

from __future__ import annotations

import json
import os
from functools import lru_cache

from openai import OpenAI


class LLMConfigError(RuntimeError):
    pass


def _env_flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


@lru_cache(maxsize=1)
def get_client() -> OpenAI:
    api_key = os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise LLMConfigError(
            "未配置 API Key。请设置 LLM_API_KEY（或 DEEPSEEK_API_KEY）后重试。"
        )

    extra_headers = {}
    raw_headers = os.getenv("LLM_EXTRA_HEADERS", "").strip()
    if raw_headers:
        try:
            extra_headers = json.loads(raw_headers)
        except json.JSONDecodeError as e:
            raise LLMConfigError(f"LLM_EXTRA_HEADERS 不是合法 JSON: {e}") from e

    return OpenAI(
        api_key=api_key,
        base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com"),
        default_headers=extra_headers or None,
    )


def get_model() -> str:
    return os.getenv("LLM_MODEL", "deepseek-v4-flash")


def chat(messages: list[dict], tools: list[dict] | None = None, temperature: float = 0.0):
    kwargs = {
        "model": get_model(),
        "messages": messages,
        "temperature": temperature,
    }
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"
    if _env_flag("LLM_DISABLE_THINKING"):
        kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}

    resp = get_client().chat.completions.create(**kwargs)
    usage = {
        "prompt": getattr(resp.usage, "prompt_tokens", 0) or 0,
        "completion": getattr(resp.usage, "completion_tokens", 0) or 0,
    }
    return resp.choices[0].message, usage
