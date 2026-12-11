"""运行配置：只从环境变量 / week09/.env 读取，不落盘任何密钥。"""

import os
from dataclasses import dataclass
from pathlib import Path

WEEK09 = Path(__file__).resolve().parents[1]
ENV_FILE = WEEK09 / ".env"

DEFAULT_MODEL = "claude-opus-5-5"

# 这个 key 只有在不依赖 ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN 时才需要填
API_KEY_ENV = "LLM_API_KEY"


def load_env_file(path=ENV_FILE):
    """极简 .env 解析：KEY=VALUE，忽略注释与空行；已存在的环境变量优先。"""
    path = Path(path)
    if not path.is_file():
        return {}
    loaded = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value
            loaded[key] = value
    return loaded


def has_credentials():
    """SDK 的凭据来源：显式 api_key 优先，其次这两个环境变量，最后是本地 profile。"""
    return bool(
        os.getenv(API_KEY_ENV)
        or os.getenv("ANTHROPIC_API_KEY")
        or os.getenv("ANTHROPIC_AUTH_TOKEN")
    )


@dataclass
class Settings:
    api_key: str = ""
    model: str = DEFAULT_MODEL
    max_steps: int = 8
    max_tokens: int = 8000
    effort: str = "high"
    request_timeout: float = 120.0
    base_url: str = ""

    @classmethod
    def load(cls, env_file=ENV_FILE):
        load_env_file(env_file)
        return cls(
            api_key=os.getenv(API_KEY_ENV, ""),
            model=os.getenv("LLM_MODEL", DEFAULT_MODEL),
            max_steps=int(os.getenv("AGENT_MAX_STEPS", "8")),
            max_tokens=int(os.getenv("LLM_MAX_TOKENS", "8000")),
            effort=os.getenv("LLM_EFFORT", "high"),
            request_timeout=float(os.getenv("LLM_TIMEOUT", "120")),
            base_url=os.getenv("ANTHROPIC_BASE_URL", ""),
        )

    def require_credentials(self):
        if self.api_key:
            return self.api_key
        if has_credentials():
            return None                      # 交给 SDK 自己解析
        raise SystemExit(
            "没有找到 Anthropic 凭据。任选一种：\n"
            f"  1) 在 {ENV_FILE} 里填 {API_KEY_ENV}=sk-ant-...\n"
            "  2) export ANTHROPIC_API_KEY=sk-ant-...\n"
            "  3) 登录后由 SDK 自动读取本地 profile"
        )
