"""配置与路径：所有默认路径都解析到 homework/ 目录内部，不依赖运行时的当前目录。"""

from __future__ import annotations

import json
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

# homework/ 目录：所有默认输入输出都落在这里，与外部目录无关
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCES = ROOT / "sources.json"
DEFAULT_OUTPUT_DIR = ROOT / "outputs"

DEFAULT_TZ = "Asia/Shanghai"
DEFAULT_WINDOW_HOURS = 24
DEFAULT_LIMIT_PER_SOURCE = 20
DEFAULT_TIMEOUT = 15.0

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)

REQUIRED_SOURCE_KEYS = ("id", "name", "url")


def load_sources(path: str | Path | None = None) -> dict:
    """读取 sources.json 并校验；返回含 timezone / window_hours / sources 的配置 dict。"""
    p = Path(path) if path else DEFAULT_SOURCES
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ValueError(f"找不到新闻源配置：{p}") from None
    except json.JSONDecodeError as e:
        raise ValueError(f"新闻源配置不是合法 JSON：{p}（{e}）") from None

    if not isinstance(data, dict) or not isinstance(data.get("sources"), list):
        raise ValueError("新闻源配置顶层必须是对象，且包含 sources 列表")

    seen: set[str] = set()
    for i, src in enumerate(data["sources"]):
        if not isinstance(src, dict):
            raise ValueError(f"sources[{i}] 必须是对象")
        for key in REQUIRED_SOURCE_KEYS:
            if not isinstance(src.get(key), str) or not src[key].strip():
                raise ValueError(f"sources[{i}] 缺少字段 {key}")
        url = src["url"].strip()
        if not url.startswith(("http://", "https://")):
            raise ValueError(f"sources[{i}].url 必须是 http/https：{url}")
        if src["id"] in seen:
            raise ValueError(f"新闻源 id 重复：{src['id']}")
        seen.add(src["id"])

    data.setdefault("timezone", DEFAULT_TZ)
    data.setdefault("window_hours", DEFAULT_WINDOW_HOURS)
    data.setdefault("limit_per_source", DEFAULT_LIMIT_PER_SOURCE)
    data.setdefault("timeout", DEFAULT_TIMEOUT)
    return data


def get_tz(name: str | None = None) -> ZoneInfo:
    """按名字取时区；名字无效时抛 ValueError（调用方转成友好错误）。"""
    tz_name = name or DEFAULT_TZ
    try:
        return ZoneInfo(tz_name)
    except (ZoneInfoNotFoundError, ValueError):
        raise ValueError(f"无法识别的时区：{tz_name}") from None
