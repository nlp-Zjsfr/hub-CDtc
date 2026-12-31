"""
统一的 LLM 客户端（沿用 week11作业/common/llm_client.py）。

只依赖 OpenAI 兼容接口，base_url / api_key / model 全部走环境变量，
换服务商（官方 DeepSeek、自建 vLLM、任意兼容网关）不需要改代码。

注意：这里刻意保持**同步**实现（用 OpenAI 同步客户端）。harness 里对模型的调用
统一走 `await asyncio.to_thread(llm_client.chat, ...)`，让多个 subagent 的模型调用
能真正并发跑在不同线程上——这是「并行派发」在墙钟时间上真的省下来的前提。

环境变量：
  LLM_API_KEY        必填。也接受 DEEPSEEK_API_KEY 作为别名
  LLM_BASE_URL       默认 https://api.deepseek.com
  LLM_MODEL          默认 deepseek-chat
  LLM_EXTRA_HEADERS  可选，JSON 字符串（按网关要求填）
  LLM_DISABLE_THINKING  设为 1 时关闭部分推理模型的思考模式
"""

import json
import os
from functools import lru_cache

from openai import OpenAI


class LLMConfigError(RuntimeError):
    """缺少必要配置时抛出，让错误在启动阶段暴露，而不是变成调用处难懂的 401。"""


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

    # 额外请求头用 JSON 传入，不硬编码：不同网关的鉴权/路由头各不相同。
    extra_headers = {}
    raw_headers = os.getenv("LLM_EXTRA_HEADERS", "").strip()
    if raw_headers:
        try:
            extra_headers = json.loads(raw_headers)
        except json.JSONDecodeError as e:
            raise LLMConfigError(f"LLM_EXTRA_HEADERS 不是合法 JSON: {e}") from e

    return OpenAI(api_key=api_key, base_url=base_url, default_headers=extra_headers or None)


def get_model() -> str:
    return os.getenv("LLM_MODEL", "deepseek-chat")


def build_extra_body() -> dict:
    """推理模型会先输出一大段思考 token，max_tokens 给小了正文会变空。"""
    if not _env_flag("LLM_DISABLE_THINKING"):
        return {}
    return {"chat_template_kwargs": {"enable_thinking": False}}


def chat(messages: list[dict], tools: list[dict] | None = None, temperature: float = 0.0,
         timeout: float | None = None):
    """单次对话调用，返回 (message, usage)。

    temperature 默认 0：演示要「同一个问题、同一条轨迹」，否则结果会飘。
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
    if timeout:
        kwargs["timeout"] = timeout

    extra_body = build_extra_body()
    if extra_body:
        kwargs["extra_body"] = extra_body

    resp = client.chat.completions.create(**kwargs)

    # 网关偶发返回 200 但 choices 为空（限流 / 内容审核 / 上游抖动）。
    if not getattr(resp, "choices", None):
        reason = getattr(resp, "error", None) or "choices 为空（上游未返回候选）"
        raise RuntimeError(f"模型返回异常：{reason}")

    usage = {
        "prompt": getattr(resp.usage, "prompt_tokens", 0) or 0,
        "completion": getattr(resp.usage, "completion_tokens", 0) or 0,
    }
    return resp.choices[0].message, usage
