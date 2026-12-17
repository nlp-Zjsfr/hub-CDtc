"""
统一的 OpenAI 兼容模型客户端。

为什么单独抽一层：
  工具、循环、三种接入方式都要发请求。如果各自 new 一个客户端，
  「网关地址」「超时」「额外请求头」就会散落各处，换一次服务商要改十几个地方。

约定：
  · 一切配置走环境变量，代码里不出现任何 key 或私有网关地址；
  · 默认指向 DeepSeek 官方，换服务商只改 LLM_BASE_URL / LLM_MODEL 两行环境变量；
  · 部分自建网关需要自定义鉴权头，用 LLM_EXTRA_HEADERS 以 JSON 注入。

环境变量：
  LLM_API_KEY           必填；同时接受 DEEPSEEK_API_KEY 作别名
  LLM_BASE_URL          默认 https://api.deepseek.com
  LLM_MODEL             默认 deepseek-chat
  LLM_EXTRA_HEADERS     可选，JSON 字符串，如 {"X-Gateway-Key":"..."}
  LLM_DISABLE_THINKING  置 1 时关闭推理模型的思考模式（避免思考 token 挤掉正文）
"""

from __future__ import annotations

import json
import os
from functools import lru_cache

from openai import OpenAI

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-chat"


class LLMConfigError(RuntimeError):
    """配置缺失/非法时抛出：让问题在「启动那一刻」暴露，而不是在深层调用栈里变成 401。"""


def _env_flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


def is_configured() -> bool:
    return bool(os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY"))


@lru_cache(maxsize=1)
def get_client() -> OpenAI:
    api_key = os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise LLMConfigError(
            "未配置 API Key：请设置环境变量 LLM_API_KEY（或 DEEPSEEK_API_KEY）后重试。"
        )

    base_url = os.getenv("LLM_BASE_URL", DEFAULT_BASE_URL)

    extra_headers: dict = {}
    raw = os.getenv("LLM_EXTRA_HEADERS", "").strip()
    if raw:
        try:
            extra_headers = json.loads(raw)
        except json.JSONDecodeError as exc:  # noqa: PERF203
            raise LLMConfigError(f"LLM_EXTRA_HEADERS 不是合法 JSON：{exc}") from exc

    return OpenAI(api_key=api_key, base_url=base_url, default_headers=extra_headers or None)


def get_model() -> str:
    return os.getenv("LLM_MODEL", DEFAULT_MODEL)


def build_extra_body() -> dict:
    """
    推理模型会先吐一大段思考 token，max_tokens 给小了正文就被吃空。
    演示与评测都不需要思考过程，通过环境变量一键关掉。
    """
    if _env_flag("LLM_DISABLE_THINKING"):
        return {"chat_template_kwargs": {"enable_thinking": False}}
    return {}


def chat(messages: list[dict], tools: list[dict] | None = None, temperature: float = 0.0):
    """
    发一次对话请求，返回 (message, usage)。

    temperature 默认 0：调研类任务要的是「可复现」，默认温度会让同一问题
    每次给出不同的检索路径，评测时无法对齐。
    """
    client = get_client()
    kwargs: dict = {
        "model": get_model(),
        "messages": messages,
        "temperature": temperature,
    }
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"

    extra_body = build_extra_body()
    if extra_body:
        kwargs["extra_body"] = extra_body

    resp = client.chat.completions.create(**kwargs)

    # 网关偶发返回 200 但 choices 为空（限流 / 内容审核 / 上游抖动）。
    # 不在这里拦，上层拿到的是难懂的 TypeError；宁可抛带原文的错误。
    if not getattr(resp, "choices", None):
        reason = getattr(resp, "error", None) or "choices 为空（上游未返回候选）"
        raise RuntimeError(f"模型返回异常：{reason}")

    usage = {
        "prompt": getattr(getattr(resp, "usage", None), "prompt_tokens", 0) or 0,
        "completion": getattr(getattr(resp, "usage", None), "completion_tokens", 0) or 0,
    }
    return resp.choices[0].message, usage
