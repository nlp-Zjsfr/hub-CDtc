"""
统一的 DeepSeek / OpenAI 兼容 LLM 客户端。

默认所有 Agent（主 Agent 与 12 个派生国家 Subagent）均调用 DeepSeek API：
  - LLM_API_KEY 或 DEEPSEEK_API_KEY（必填；也支持在 week12/.env 中配置）
  - LLM_BASE_URL       默认 https://api.deepseek.com
  - LLM_MODEL          默认 deepseek-v4-flash（可按需覆写为 deepseek-chat / deepseek-reasoner）
  - LLM_EXTRA_HEADERS  可选，JSON 对象字符串
  - LLM_DISABLE_THINKING 设为 1/true 时关闭部分推理模型的思考模式
"""

from __future__ import annotations

import json
import os
import threading
from functools import lru_cache

from openai import OpenAI

from common.paths import ROOT

try:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env", override=False)
except Exception:
    pass

DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_DEFAULT_MODEL = "deepseek-v4-flash"

_CLIENT_LOCK = threading.Lock()


class LLMConfigError(RuntimeError):
    """缺少必要配置时抛出，让错误在调用前就明确暴露。"""


def _env_flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _resolve_api_key() -> tuple[str, str] | None:
    if os.getenv("DEEPSEEK_API_KEY", "").strip():
        return os.environ["DEEPSEEK_API_KEY"].strip(), "DEEPSEEK_API_KEY"
    if os.getenv("LLM_API_KEY", "").strip():
        return os.environ["LLM_API_KEY"].strip(), "LLM_API_KEY"
    return None


def get_base_url() -> str:
    return os.getenv("LLM_BASE_URL", "").strip() or DEEPSEEK_BASE_URL


def get_model() -> str:
    return os.getenv("LLM_MODEL", "").strip() or DEEPSEEK_DEFAULT_MODEL


def describe_config() -> dict:
    """查看当前 DeepSeek 配置状态，不泄露密钥原文。"""
    found = _resolve_api_key()
    return {
        "configured": bool(found),
        "via": found[1] if found else None,
        "provider": "DeepSeek API",
        "base_url": get_base_url(),
        "model": get_model(),
    }


@lru_cache(maxsize=1)
def _build_client(api_key: str, base_url: str, raw_headers: str) -> OpenAI:
    extra_headers = {}
    if raw_headers:
        try:
            extra_headers = json.loads(raw_headers)
        except json.JSONDecodeError as e:
            raise LLMConfigError(f"LLM_EXTRA_HEADERS 不是合法 JSON: {e}") from e
    return OpenAI(
        api_key=api_key,
        base_url=base_url,
        default_headers=extra_headers or None,
    )


def get_client() -> OpenAI:
    found = _resolve_api_key()
    if not found:
        raise LLMConfigError(
            "未配置 DeepSeek API Key。请设置环境变量 DEEPSEEK_API_KEY（或 LLM_API_KEY），"
            "或在 week12/.env 中写入 DEEPSEEK_API_KEY=sk-xxx 后重试。"
            "（如果仅做无密钥离线演示，可加 --offline 参数。）"
        )
    api_key, _ = found
    with _CLIENT_LOCK:
        return _build_client(
            api_key,
            get_base_url(),
            os.getenv("LLM_EXTRA_HEADERS", "").strip(),
        )


def chat(
    messages: list[dict],
    tools: list[dict] | None = None,
    temperature: float = 0.0,
    timeout: float | None = 60.0,
    max_tokens: int | None = None,
):
    """
    单次对话调用，返回 (message, usage_dict)。
    多线程并行（12 个派生 Subagent 并发）安全。
    """
    client = get_client()
    model = get_model()
    kwargs: dict = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
    }
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"
    if timeout is not None:
        kwargs["timeout"] = timeout
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    if _env_flag("LLM_DISABLE_THINKING"):
        kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}

    resp = client.chat.completions.create(**kwargs)
    if not getattr(resp, "choices", None):
        reason = getattr(resp, "error", None) or "choices 为空（上游未返回候选）"
        raise RuntimeError(f"DeepSeek 返回异常：{reason}")
    usage = {
        "model": model,
        "prompt": getattr(resp.usage, "prompt_tokens", 0) or 0,
        "completion": getattr(resp.usage, "completion_tokens", 0) or 0,
    }
    return resp.choices[0].message, usage
