"""
OpenAI 兼容的对话客户端，专门给带 tool_calls 的 ReAct 循环用。

DeepSeek 是默认网关：
  LLM_API_KEY 或 DEEPSEEK_API_KEY
  LLM_BASE_URL  默认 https://api.deepseek.com
  LLM_MODEL     默认 deepseek-v4-flash

只有在设置了 XAI_API_KEY、且没有 DeepSeek 密钥时，才走 https://api.x.ai/v1。
Cursor 桌面登录不会按本仓库的 tools schema 返回 tool_calls。
"""

from __future__ import annotations

import json
import os
from functools import lru_cache

from openai import OpenAI


class LLMConfigError(RuntimeError):
    """缺密钥或网关不可用。文案会被原样送回前端。"""


def _env_flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


DEEPSEEK_BASE = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-v4-flash"


def _api_key() -> tuple[str, str] | None:
    if os.getenv("LLM_API_KEY"):
        return os.environ["LLM_API_KEY"], "LLM_API_KEY"
    if os.getenv("DEEPSEEK_API_KEY"):
        return os.environ["DEEPSEEK_API_KEY"], "DEEPSEEK_API_KEY"
    if os.getenv("XAI_API_KEY"):
        return os.environ["XAI_API_KEY"], "XAI_API_KEY"
    return None


def _base_url(via: str) -> str:
    explicit = os.getenv("LLM_BASE_URL", "").strip()
    if explicit:
        return explicit
    if via == "XAI_API_KEY":
        return "https://api.x.ai/v1"
    return DEEPSEEK_BASE


def _model(via: str) -> str:
    explicit = os.getenv("LLM_MODEL", "").strip()
    if explicit:
        return explicit
    if via == "XAI_API_KEY":
        return "grok-4"
    return DEEPSEEK_MODEL


def describe_config() -> dict:
    """给 /health 用，不暴露密钥。"""
    found = _api_key()
    if not found:
        return {
            "configured": False,
            "via": None,
            "base_url": DEEPSEEK_BASE,
            "model": DEEPSEEK_MODEL,
            "blocked": (
                "当前进程没有 LLM_API_KEY，也没有 DEEPSEEK_API_KEY。"
                "DeepSeek 密钥需要出现在这个进程的环境里，对话循环才会开始。"
            ),
        }
    _key, via = found
    return {
        "configured": True,
        "via": via,
        "base_url": _base_url(via),
        "model": _model(via),
    }


@lru_cache(maxsize=1)
def get_client() -> OpenAI:
    extra_headers = {}
    raw_headers = os.getenv("LLM_EXTRA_HEADERS", "").strip()
    if raw_headers:
        try:
            extra_headers = json.loads(raw_headers)
        except json.JSONDecodeError as e:
            raise LLMConfigError(
                "【模型接口·调用失败】LLM_EXTRA_HEADERS 不是合法 JSON。"
                f"为什么：{e}。下一步：改成 JSON 对象，或先去掉这个环境变量。"
            ) from e

    found = _api_key()
    if not found:
        raise LLMConfigError(
            "【模型接口·调用失败】没有可用的对话密钥，Agent 循环还没开始。\n"
            "发生了什么：进程里读不到 LLM_API_KEY，也读不到 DEEPSEEK_API_KEY。\n"
            "为什么：密钥如果只写在另一个终端里，这个进程看不到。\n"
            "下一步：在启动服务的同一个终端执行\n"
            "  $env:LLM_API_KEY = \"<deepseek key>\"\n"
            "  $env:LLM_BASE_URL = \"https://api.deepseek.com\"\n"
            "  $env:LLM_MODEL = \"deepseek-v4-flash\"\n"
            "后两行可以省略，默认就是 DeepSeek。配好后重新运行。"
            "不要在没调到工具的情况下编造血缘边。"
        )
    key, via = found
    return OpenAI(
        api_key=key,
        base_url=_base_url(via),
        default_headers=extra_headers or None,
    )


def get_model() -> str:
    found = _api_key()
    via = found[1] if found else "LLM_API_KEY"
    return _model(via)


def chat(messages: list[dict], tools: list[dict] | None = None, temperature: float = 0.0):
    client = get_client()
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
    resp = client.chat.completions.create(**kwargs)
    usage = {
        "prompt": getattr(resp.usage, "prompt_tokens", 0) or 0,
        "completion": getattr(resp.usage, "completion_tokens", 0) or 0,
    }
    return resp.choices[0].message, usage
