"""Week 11 全局路径、模型与 API 配置（沿用并精简自 Week 10）。"""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def _load_env_file(env_path: Path) -> None:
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
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


_load_env_file(BASE_DIR / ".env")

DATA_DIR = BASE_DIR / "data"
NOTES_DIR = Path(
    os.getenv("STUDY_NOTES_DIR", "/Users/huifeidexitieshi/Documents/Agent_study/学习文档汇总")
)  # 个人复习笔记默认目录（支持环境变量覆盖）
CHUNKS_DIR = DATA_DIR / "chunks"     # 分块产物目录
INDEX_DIR = DATA_DIR / "index"       # 本地向量缓存目录
LOGS_DIR = DATA_DIR / "logs"         # 运行轨迹日志目录
OUTPUTS_DIR = DATA_DIR / "outputs"   # Skill 生成的复习产物目录
SKILLS_DIR = BASE_DIR / "skills"     # 标准 Skill 技能包目录

for _d in (NOTES_DIR, CHUNKS_DIR, INDEX_DIR, LOGS_DIR, OUTPUTS_DIR, SKILLS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

CHUNKS_FILE = CHUNKS_DIR / "chunks.json"
STUDY_LOG_FILE = LOGS_DIR / "study_history.jsonl"

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY") or os.getenv("LLM_API_KEY", "")
DEEPSEEK_BASE_URL = (
    os.getenv("DEEPSEEK_BASE_URL") or os.getenv("LLM_BASE_URL") or "https://api.deepseek.com"
).rstrip("/")
DEEPSEEK_CHAT_MODEL = (
    os.getenv("DEEPSEEK_CHAT_MODEL") or os.getenv("LLM_MODEL") or "deepseek-chat"
)


def resolve_local_model(dir_name: str, fallback_repo: str) -> str:
    """向上逐级查找本地 pretrain_models/<dir_name>，命中则纯离线加载。"""
    for parent in BASE_DIR.parents:
        cand = parent / "pretrain_models" / dir_name
        if cand.is_dir() and (any(cand.glob("*.safetensors")) or (cand / "pytorch_model.bin").exists()):
            return str(cand)
    return fallback_repo


LOCAL_EMBEDDING_MODEL = resolve_local_model("bge-small-zh-v1.5", "BAAI/bge-small-zh-v1.5")
LOCAL_RERANKER_MODEL = resolve_local_model("bge-reranker-base", "BAAI/bge-reranker-base")
