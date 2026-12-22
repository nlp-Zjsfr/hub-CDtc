"""全局路径与 DeepSeek API 配置。"""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def _load_env_file(env_path: Path) -> None:
    """优先使用 python-dotenv；未安装时退回轻量原生解析，保证开箱即用。"""
    try:
        from dotenv import load_dotenv

        load_dotenv(env_path)
        return
    except ImportError:
        pass

    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


_load_env_file(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
CHUNKS_DIR = DATA_DIR / "chunks"
INDEX_DIR = DATA_DIR / "index"
LOGS_DIR = DATA_DIR / "logs"

for _d in (RAW_DIR, CHUNKS_DIR, INDEX_DIR, LOGS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

CHUNKS_FILE = CHUNKS_DIR / "chunks.json"
QA_LOG_FILE = LOGS_DIR / "qa_history.jsonl"

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY") or os.getenv("LLM_API_KEY", "")
DEEPSEEK_BASE_URL = (
    os.getenv("DEEPSEEK_BASE_URL") or os.getenv("LLM_BASE_URL") or "https://api.deepseek.com"
).rstrip("/")
DEEPSEEK_CHAT_MODEL = (
    os.getenv("DEEPSEEK_CHAT_MODEL") or os.getenv("LLM_MODEL") or "deepseek-chat"
)

DEEPSEEK_SEARCH_URL = f"{DEEPSEEK_BASE_URL}/v1/tools/search"
DEEPSEEK_FETCH_URL = f"{DEEPSEEK_BASE_URL}/v1/tools/fetch"


def resolve_local_model(dir_name: str, fallback_repo: str) -> str:
    """向上逐级查找本地 pretrain_models/<dir_name>，命中则返回本地路径实现离线加载。"""
    for parent in BASE_DIR.parents:
        cand = parent / "pretrain_models" / dir_name
        if cand.is_dir() and (any(cand.glob("*.safetensors")) or (cand / "pytorch_model.bin").exists()):
            return str(cand)
    return fallback_repo


LOCAL_EMBEDDING_MODEL = resolve_local_model("bge-small-zh-v1.5", "BAAI/bge-small-zh-v1.5")
LOCAL_RERANKER_MODEL = resolve_local_model("bge-reranker-base", "BAAI/bge-reranker-base")
