"""OpenAI 兼容对话。默认 DeepSeek。"""

from __future__ import annotations

import json
import os
from functools import lru_cache

from openai import OpenAI


class LLMConfigError(RuntimeError):
    pass


DEEPSEEK_BASE = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-v4-flash"


def _env_flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _api_key() -> tuple[str, str] | None:
    if os.getenv("LLM_API_KEY"):
        return os.environ["LLM_API_KEY"], "LLM_API_KEY"
    if os.getenv("DEEPSEEK_API_KEY"):
        return os.environ["DEEPSEEK_API_KEY"], "DEEPSEEK_API_KEY"
    return None


def _base_url(via: str) -> str:
    explicit = os.getenv("LLM_BASE_URL", "").strip()
    if explicit:
        return explicit
    return DEEPSEEK_BASE


def _model() -> str:
    explicit = os.getenv("LLM_MODEL", "").strip()
    return explicit or DEEPSEEK_MODEL


def describe_config() -> dict:
    found = _api_key()
    if not found:
        return {
            "configured": False,
            "via": None,
            "base_url": DEEPSEEK_BASE,
            "model": DEEPSEEK_MODEL,
            "blocked": (
                "当前进程没有 LLM_API_KEY，也没有 DEEPSEEK_API_KEY。"
                "检索和图查询不需要密钥。对话循环需要在这个进程里设置密钥。"
            ),
        }
    _key, via = found
    return {
        "configured": True,
        "via": via,
        "base_url": _base_url(via),
        "model": _model(),
    }


@lru_cache(maxsize=1)
def get_client() -> OpenAI:
    found = _api_key()
    if not found:
        raise LLMConfigError(describe_config()["blocked"])
    key, via = found
    extra_headers = {}
    raw_headers = os.getenv("LLM_EXTRA_HEADERS", "").strip()
    if raw_headers:
        extra_headers = json.loads(raw_headers)
    return OpenAI(api_key=key, base_url=_base_url(via), default_headers=extra_headers or None)


def chat(messages: list[dict], tools: list[dict] | None = None, temperature: float = 0.0):
    client = get_client()
    kwargs = {
        "model": _model(),
        "messages": messages,
        "temperature": temperature,
    }
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"
    if _env_flag("LLM_DISABLE_THINKING"):
        kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
    resp = client.chat.completions.create(**kwargs)
    usage = {
        "prompt": getattr(resp.usage, "prompt_tokens", 0) or 0,
        "completion": getattr(resp.usage, "completion_tokens", 0) or 0,
    }
    return resp.choices[0].message, usage
