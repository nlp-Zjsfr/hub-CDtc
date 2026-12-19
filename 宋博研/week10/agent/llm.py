"""LLM 客户端：Anthropic Messages API，默认 Claude Sonnet。"""
import anthropic

from . import config


class LLMConfigError(RuntimeError):
    """缺少 API Key 时抛出，在启动阶段就给出清晰提示。"""


def get_client() -> anthropic.Anthropic:
    api_key = config.get_api_key()
    if not api_key:
        raise LLMConfigError(
            "未配置 ANTHROPIC_API_KEY（或 ANTHROPIC_AUTH_TOKEN）环境变量"
        )
    kwargs = {"api_key": api_key, "timeout": config.DEFAULT_TIMEOUT}
    base_url = config.get_base_url()
    if base_url:
        kwargs["base_url"] = base_url
    return anthropic.Anthropic(**kwargs)
