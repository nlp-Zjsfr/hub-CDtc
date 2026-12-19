"""配置：全部从环境变量读取，不读写本目录以外的任何文件。"""
import os

DEFAULT_MODEL = "claude-sonnet-5-5"
DEFAULT_MAX_STEPS = 8
DEFAULT_TIMEOUT = 60.0


def get_model() -> str:
    """模型名，默认 Claude Sonnet。"""
    return os.getenv("HOMEWORK_MODEL", DEFAULT_MODEL)


def get_api_key() -> str:
    """Anthropic 风格的 Key（兼容 Claude Code 的 ANTHROPIC_AUTH_TOKEN）。"""
    return os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN") or ""


def get_base_url() -> str | None:
    """可选的自定义网关地址。"""
    return os.getenv("ANTHROPIC_BASE_URL") or None
