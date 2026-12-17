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


def _validate_api_key(api_key: str) -> str:
    key = (api_key or "").strip()
    if not key:
        raise LLMConfigError(
            "未配置 API Key。请设置 LLM_API_KEY（或 DEEPSEEK_API_KEY）后重试。"
        )
    # HTTP Header 必须是 ASCII；把「sk-你的key」这种占位符原样粘贴会触发 UnicodeEncodeError
    try:
        key.encode("ascii")
    except UnicodeEncodeError:
        raise LLMConfigError(
            "API Key 含非 ASCII 字符（常见原因：把示例里的「sk-你的key」原样粘贴了）。"
            "请换成控制台里的真实 Key，例如 sk-xxxxxxxx。"
        ) from None
    if "你的" in key or key in {"sk-xxxx", "sk-your-key"}:
        raise LLMConfigError(
            "API Key 仍是占位符。请设置真实的 DeepSeek Key："
            '$env:LLM_API_KEY = "sk-xxxxxxxx"'
        )
    # 常见笔误：sk-sk-xxxx（多写了一个 sk-）
    if key.startswith("sk-sk-"):
        raise LLMConfigError(
            "API Key 多写了一个 sk- 前缀。正确格式只有一个前缀，例如 sk-xxxxxxxx。"
        )
    return key


@lru_cache(maxsize=1)
def get_client() -> OpenAI:
    api_key = _validate_api_key(
        os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY") or ""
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
    # DeepSeek 文档现用 deepseek-flash；旧名 deepseek-v4-flash 仍可被网关接受
    return os.getenv("LLM_MODEL", "deepseek-flash")


PROXY_HINT = (
    "无法访问 api.deepseek.com（公司网常见：代理 407 / DNS 解析失败）。可试：\n"
    "  1) 先看当前代理：\n"
    "     echo $env:HTTP_PROXY; echo $env:HTTPS_PROXY\n"
    "  2) 公司网：代理 URL 中带账号密码（用环境变量，勿写进代码）\n"
    '     $env:HTTP_PROXY  = "http://USER:PASS@proxy-host:8080"\n'
    '     $env:HTTPS_PROXY = $env:HTTP_PROXY\n'
    "  3) 手机热点：清掉代理后再跑\n"
    "     Remove-Item Env:HTTP_PROXY, Env:HTTPS_PROXY, Env:http_proxy, Env:https_proxy, Env:ALL_PROXY, Env:all_proxy -ErrorAction SilentlyContinue\n"
    "  4) 测 DNS：  nslookup api.deepseek.com"
)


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
        kwargs["extra_body"] = {"thinking": {"type": "disabled"}}

    try:
        resp = get_client().chat.completions.create(**kwargs)
    except Exception as e:
        text = f"{type(e).__name__}: {e}"
        cause = getattr(e, "__cause__", None)
        while cause is not None:
            text += f" | {type(cause).__name__}: {cause}"
            cause = getattr(cause, "__cause__", None)
        if any(k in text for k in ("407", "Proxy", "getaddrinfo", "11001", "ConnectError", "Connection error")):
            raise LLMConfigError(f"无法连接 DeepSeek API（网络/代理）。\n{PROXY_HINT}") from e
        raise
    usage = {
        "prompt": getattr(resp.usage, "prompt_tokens", 0) or 0,
        "completion": getattr(resp.usage, "completion_tokens", 0) or 0,
    }
    return resp.choices[0].message, usage
