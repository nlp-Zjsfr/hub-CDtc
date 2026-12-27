"""项目路径、环境变量与默认值。

Windows 下 DSH / 终端有时不会继承“用户级环境变量”，所以这里在环境变量
缺失时回退读取 HKCU\\Environment。这样网页服务和命令行工具都能读到
DEEPSEEK_API_KEY。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
DEFAULT_INDEX_PATH = DATA_DIR / "index.json"
DEFAULT_SLIDES_DIR = DATA_DIR / "slides"
DEFAULT_SOURCE_PATH = DATA_DIR / "deck.pptx"
DEFAULT_VISION_CACHE_PATH = DATA_DIR / "vision_cache.json"
DEFAULT_EMBEDDINGS_PATH = DATA_DIR / "embeddings.npy"
DEFAULT_EMBEDDING_META_PATH = DATA_DIR / "embedding_meta.json"

# 用户指定的本地 Qwen3-Embedding-0.6B 模型目录。
DEFAULT_EMBEDDING_MODEL_PATH = Path(r"D:\deeplearning\week10\homework\qianwen")

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-flash"
DEFAULT_VISION_MODEL = "deepseek-flash"


def env_or_registry(name: str) -> str:
    """优先读当前进程环境变量；Windows 下再回退读用户级环境变量。"""
    value = os.environ.get(name, "").strip()
    if value or os.name != "nt":
        return value
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
            return str(winreg.QueryValueEx(key, name)[0]).strip()
    except (OSError, ImportError, TypeError):
        return ""


def force_utf8() -> None:
    """让 Windows 控制台尽量以 UTF-8 输出中文。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
