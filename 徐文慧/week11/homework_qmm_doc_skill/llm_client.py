"""
文档工具：在 QMM 文档根目录里检索、按路径阅读。

文档根目录优先级：
  1. 环境变量 QMM_DOC_ROOT
  2. 作业包内 sample_docs/（脱敏样例，自测默认走这里）
  3. 本机真实文档仓（仅当目录存在时作为个人使用默认值）

工具只读 markdown，禁止跳出文档根目录。
"""

from __future__ import annotations

import os
import re
import time
from pathlib import Path

HOME = Path(__file__).resolve().parent
SAMPLE_ROOT = HOME / "sample_docs"
REAL_DOC_CANDIDATES = [
    Path(r"C:\CursorProjects\QMM\doc"),
]

_DOC_ROOT: Path | None = None
MAX_FILE_BYTES = 1_000_000
MAX_READ_CHARS = 3500
SNIPPET = 180


def set_doc_root(path: str | Path | None) -> Path:
    global _DOC_ROOT
    if path is None:
        _DOC_ROOT = None
        return get_doc_root()
    _DOC_ROOT = Path(path).expanduser().resolve()
    return _DOC_ROOT


def get_doc_root() -> Path:
    if _DOC_ROOT is not None:
        return _DOC_ROOT
    env = os.getenv("QMM_DOC_ROOT", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    return SAMPLE_ROOT.resolve()


def resolve_default_doc_root(*, prefer_real: bool = False) -> Path:
    env = os.getenv("QMM_DOC_ROOT", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    if prefer_real:
        for p in REAL_DOC_CANDIDATES:
            if p.exists():
                return p.resolve()
    return SAMPLE_ROOT.resolve()


def _ok(content: str, started: float) -> dict:
    return {
        "ok": True,
        "content": content,
        "error_type": None,
        "latency_ms": int((time.perf_counter() - started) * 1000),
    }


def _fail(content: str, started: float, error_type: str = "exec_error") -> dict:
    return {
        "ok": False,
        "content": content,
        "error_type": error_type,
        "latency_ms": int((time.perf_counter() - started) * 1000),
    }


def _safe_path(rel: str) -> Path | None:
    root = get_doc_root()
    raw = (rel or "").strip().replace("\\", "/")
    if not raw or raw.startswith("/") or ":" in raw.split("/")[0]:
        return None
    target = (root / raw).resolve()
    try:
        target.relative_to(root)
    except ValueError:
        return None
    return target


def _iter_md(root: Path):
    if not root.exists():
        return
    for p in root.rglob("*.md"):
        if any(part.startswith(".") for part in p.relative_to(root).parts):
            continue
        if p.stat().st_size > MAX_FILE_BYTES:
            continue
        yield p


def _terms(query: str) -> list[str]:
    raw = re.sub(r"[，。、；：？?！!（）()\[\]【】,/|]+", " ", query or "")
    terms = [t for t in raw.split() if len(t) >= 2]
    # 中文长句再补相邻二字，避免整句当一个词导致 0 命中
    extra: list[str] = []
    for t in terms:
        if re.search(r"[\u4e00-\u9fff]", t) and len(t) > 2:
            extra.extend(t[i : i + 2] for i in range(len(t) - 1))
    out: list[str] = []
    for t in terms + extra:
        if t not in out:
            out.append(t)
    return out[:24]


def search_doc(query: str, module: str = "", top_k: int = 6) -> dict:
    """按关键词搜文档，返回路径、标题和命中片段。"""
    started = time.perf_counter()
    root = get_doc_root()
    if not root.exists():
        return _fail(f"文档根目录不存在：{root}。请设置 QMM_DOC_ROOT。不要编造口径。", started)
    q = (query or "").strip()
    if not q:
        return _fail("query 不能为空。不要编造。", started)
    try:
        top_k = max(1, min(int(top_k or 6), 10))
    except (TypeError, ValueError):
        top_k = 6

    terms = _terms(q)
    module = (module or "").strip().replace("\\", "/").strip("/")
    hits: list[tuple[int, str, str, str]] = []
    for path in _iter_md(root):
        rel = path.relative_to(root).as_posix()
        if module and not rel.lower().startswith(module.lower()):
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        title = next((ln.lstrip("# ").strip() for ln in text.splitlines() if ln.startswith("#")), path.stem)
        blob = f"{rel}\n{title}\n{text}"
        score = 0
        for t in terms:
            if t.lower() in rel.lower():
                score += 4
            if t.lower() in title.lower():
                score += 3
            score += blob.lower().count(t.lower())
        if score <= 0:
            continue
        idx = -1
        low = text.lower()
        for t in terms:
            idx = low.find(t.lower())
            if idx >= 0:
                break
        if idx < 0:
            snippet = text[:SNIPPET].replace("\n", " ")
        else:
            a = max(0, idx - 40)
            snippet = text[a : a + SNIPPET].replace("\n", " ")
        hits.append((score, rel, title, snippet))

    hits.sort(key=lambda x: (-x[0], x[1]))
    hits = hits[:top_k]
    if not hits:
        return _ok(
            f"在 {root} 中没有命中「{q}」。换个关键词或去掉 module 再搜。不要编造口径。",
            started,
        )
    lines = [f"文档根目录：{root}", f"查询：{q}", f"命中 {len(hits)} 份："]
    for i, (score, rel, title, snippet) in enumerate(hits, 1):
        lines.append(f"{i}. {rel}  |  {title}  |  score={score}")
        lines.append(f"   {snippet}")
    lines.append("下一步请用 read_doc 读原文，不要只根据片段下结论。")
    return _ok("\n".join(lines), started)


def read_doc(path: str, start_line: int = 1, max_lines: int = 80) -> dict:
    """按相对路径读取一份 markdown。"""
    started = time.perf_counter()
    target = _safe_path(path)
    if target is None:
        return _fail("path 必须是文档根目录内的相对路径，禁止跳出根目录。不要编造。", started)
    if not target.exists() or not target.is_file():
        return _fail(f"找不到文件：{path}。先用 search_doc 确认路径。不要编造。", started)
    if target.suffix.lower() != ".md":
        return _fail("只允许读取 markdown 文档。", started)
    try:
        start_line = max(1, int(start_line or 1))
        max_lines = max(10, min(int(max_lines or 80), 160))
    except (TypeError, ValueError):
        start_line, max_lines = 1, 80
    text = target.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    chunk = lines[start_line - 1 : start_line - 1 + max_lines]
    body = "\n".join(chunk)
    if len(body) > MAX_READ_CHARS:
        body = body[:MAX_READ_CHARS] + "\n…（已截断，请缩小范围或加大 start_line 继续读）"
    header = (
        f"文件：{target.relative_to(get_doc_root()).as_posix()}\n"
        f"行号：{start_line}–{start_line + len(chunk) - 1} / 共 {len(lines)} 行\n"
        "----\n"
    )
    return _ok(header + body, started)


def read_skill_ref(name: str) -> dict:
    """读取当前技能 references/ 下的补充材料。"""
    started = time.perf_counter()
    raw = (name or "").strip().replace("\\", "/")
    if not raw or "/" in raw or raw.startswith("."):
        return _fail("name 只能是 references 下的文件名，例如 module_map.md。", started)
    path = HOME / "skills" / "qmm_doc_lookup" / "references" / raw
    if not path.exists():
        available = sorted(
            p.name for p in (HOME / "skills" / "qmm_doc_lookup" / "references").glob("*.md")
        )
        return _fail(f"没有这份引用：{raw}。可用：{', '.join(available)}。", started)
    text = path.read_text(encoding="utf-8")
    if len(text) > MAX_READ_CHARS:
        text = text[:MAX_READ_CHARS] + "\n…（已截断）"
    return _ok(f"技能引用：{raw}\n----\n{text}", started)


SEARCH_DOC_SPEC = {
    "type": "function",
    "function": {
        "name": "search_doc",
        "description": (
            "在 QMM 文档仓里按关键词检索 markdown，返回路径、标题和命中片段。"
            "用于先定位该看哪几份 PRD / Tech Spec / 客户沟通版 / Open Questions。"
            "\n不要用于：已经知道确切路径时——那时直接用 read_doc。"
            "\n搜不到时如实说没有命中，不要编造口径。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "检索词，如 KPI 名、页面名、规则关键词"},
                "module": {
                    "type": "string",
                    "description": "可选，限定子目录，如 projectAnalysis/EPA2-CV-ADAS 或 01Overall",
                },
                "top_k": {"type": "integer", "description": "返回条数，默认 6，最多 10"},
            },
            "required": ["query"],
        },
    },
}

READ_DOC_SPEC = {
    "type": "function",
    "function": {
        "name": "read_doc",
        "description": (
            "按相对路径读取一份文档原文。路径来自 search_doc 的结果。"
            "文档很长时用 start_line / max_lines 分段读，优先读文首变更记录和口径章节。"
            "\n不要根据文件名猜测口径。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "相对文档根目录的路径，如 AGENTS.md"},
                "start_line": {"type": "integer", "description": "起始行，默认 1"},
                "max_lines": {"type": "integer", "description": "最多读多少行，默认 80"},
            },
            "required": ["path"],
        },
    },
}

READ_SKILL_REF_SPEC = {
    "type": "function",
    "function": {
        "name": "read_skill_ref",
        "description": (
            "读取技能 references/ 里的补充表，例如 module_map.md、conflict_rules.md。"
            "只在技能正文点名需要查表时调用。不要用它代替 read_doc 读业务文档。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "文件名，如 module_map.md"},
            },
            "required": ["name"],
        },
    },
}
