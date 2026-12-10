"""
统一的 LLM 客户端（OpenAI 兼容）。

Agent = Model + Harness。这里的 Model 就是「负责决策、选择工具」的大模型。
本模块只做一件事：把「问模型一句话」抽象成一个函数调用，其余全部走环境
变量，换服务商（官方 DeepSeek / 自建 vLLM / 任意兼容网关）不用改代码。

环境变量：
  LLM_API_KEY        必填；也接受 DEEPSEEK_API_KEY 作为别名
  LLM_BASE_URL       默认 https://api.deepseek.com
  LLM_MODEL          默认 deepseek-v4-flash
  LLM_EXTRA_HEADERS  可选，JSON 字符串，部分网关需要额外鉴权/路由头时使用
  LLM_DISABLE_THINKING  设为 1 时关闭推理模型的思考模式（避免思考 token 吃光 max_tokens）
"""

import json
import os
from functools import lru_cache

from openai import OpenAI


class LLMConfigError(RuntimeError):
    """缺少必要配置时抛出，让错误在启动阶段就暴露，而不是变成难懂的 401。"""


def _env_flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


@lru_cache(maxsize=1)
def get_client() -> OpenAI:
    api_key = os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise LLMConfigError(
            "未配置 API Key。请设置 LLM_API_KEY（或 DEEPSEEK_API_KEY）环境变量后重试。"
        )

    base_url = os.getenv("LLM_BASE_URL", "https://api.deepseek.com")

    extra_headers = {}
    raw_headers = os.getenv("LLM_EXTRA_HEADERS", "").strip()
    if raw_headers:
        try:
            extra_headers = json.loads(raw_headers)
        except json.JSONDecodeError as e:
            raise LLMConfigError(f"LLM_EXTRA_HEADERS 不是合法 JSON: {e}") from e

    return OpenAI(api_key=api_key, base_url=base_url, default_headers=extra_headers or None)


def get_model() -> str:
    return os.getenv("LLM_MODEL", "deepseek-v4-flash")


def build_extra_body() -> dict:
    """推理模型会先输出一大段思考 token；演示场景里关掉更省时省钱。"""
    if not _env_flag("LLM_DISABLE_THINKING"):
        return {}
    return {"chat_template_kwargs": {"enable_thinking": False}}


def chat(messages: list[dict], tools: list[dict] | None = None, temperature: float = 0.0):
    """
    单次对话调用，返回 (message, usage)。

    temperature 默认 0：演示要的是「同一个问题、同一条轨迹」，默认温度会让
    结果在课堂上漂，看起来像 bug。
    """
    client = get_client()
    kwargs = {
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
    usage = {
        "prompt": getattr(resp.usage, "prompt_tokens", 0) or 0,
        "completion": getattr(resp.usage, "completion_tokens", 0) or 0,
    }
    return resp.choices[0].message, usage
