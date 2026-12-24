"""阶段 1~2：从用户指定的任意本地路径扫描文档 → 清洗提取 → 层级语义分块 → 提炼结构化知识大纲。

支持格式：.md / .txt / .json（若环境安装了 pymupdf / python-docx，自动支持 .pdf / .docx）。
"""

import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import CHUNKS_FILE, DATA_DIR, NOTES_DIR

OUTLINE_JSON_FILE = DATA_DIR / "outline.json"
OUTLINE_MD_FILE = DATA_DIR / "outline.md"

SUPPORTED_EXTS = {".md", ".txt", ".json", ".pdf", ".docx", ".pptx"}
MD_HEADING_PAT = re.compile(r"^(#{1,4})\s+(.+)$")
CN_HEADING_PAT = re.compile(
    r"^(第[一二三四五六七八九十百千万零\d]+[章节条款]|[一二三四五六七八九十]+、|（[一二三四五六七八九十\d]+）)\s*(.*)$"
)
SPLIT_PAT = re.compile(
    r"(?=(?:^|\n)(?:#{1,4}\s+|第[一二三四五六七八九十百千万零\d]+[章节条款]|[一二三四五六七八九十]+、))"
)


def extract_text_from_file(path: Path) -> str:
    """按文件扩展名提取纯文本内容。"""
    ext = path.suffix.lower()
    if ext in (".md", ".txt"):
        return path.read_text(encoding="utf-8", errors="replace")
    if ext == ".json":
        obj = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        if isinstance(obj, dict):
            return str(obj.get("content") or obj.get("text") or json.dumps(obj, ensure_ascii=False))
        return json.dumps(obj, ensure_ascii=False)
    if ext == ".pdf":
        try:
            import fitz  # pymupdf

            doc = fitz.open(str(path))
            return "\n".join(page.get_text("text") for page in doc)
        except ImportError:
            print(f"[warn] 跳过 PDF（未安装 pymupdf）：{path.name}")
            return ""
    if ext == ".docx":
        try:
            import docx  # python-docx

            d = docx.Document(str(path))
            return "\n".join(p.text for p in d.paragraphs if p.text.strip())
        except ImportError:
            print(f"[warn] 跳过 DOCX（未安装 python-docx）：{path.name}")
            return ""
    if ext == ".pptx":
        return _extract_pptx_text(path)
    return ""


def _extract_pptx_text(path: Path) -> str:
    """零依赖解析 .pptx（直接读取 ppt/slides/slide*.xml），按页输出 Markdown 二级标题方便提炼大纲与分块。"""
    ns = {"a": "http://schemas.openxmlformats.org/drawingml/2006/main"}
    pages: list[str] = []
    with zipfile.ZipFile(path, "r") as zf:
        slide_names = [
            n for n in zf.namelist() if re.match(r"^ppt/slides/slide\d+\.xml$", n)
        ]
        slide_names.sort(key=lambda s: int(re.search(r"slide(\d+)\.xml$", s).group(1)))
        for idx, name in enumerate(slide_names, 1):
            root = ET.fromstring(zf.read(name))
            paras: list[str] = []
            for p in root.findall(".//a:p", ns):
                txt = "".join(t.text or "" for t in p.findall(".//a:t", ns)).strip()
                if txt:
                    paras.append(txt)
            if not paras:
                continue
            slide_title = paras[0][:40]
            body = "\n".join(paras[1:]) if len(paras) > 1 else paras[0]
            pages.append(f"## 第{idx}页 {slide_title}\n{body}")
    return "\n\n".join(pages)


def clean_text(text: str) -> str:
    """清洗跨行断字、控制字符、多余空行，同时保留 Markdown/中文标题结构。"""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u3000", " ")
    text = re.sub(r"(\d+[.%％/／-]?)\s*\n\s*([0-9一二三四五六七八九十百千万亿%％元])", r"\1\2", text)
    lines = [ln.rstrip() for ln in text.splitlines()]
    cleaned: list[str] = []
    for ln in lines:
        s = ln.strip()
        if not s:
            if cleaned and cleaned[-1] != "":
                cleaned.append("")
            continue
        cleaned.append(s)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(cleaned)).strip()


def _split_long_by_sentence(unit: str, max_chars: int = 420, overlap_sents: int = 1) -> list[str]:
    sents = [s.strip() for s in re.findall(r"[^。！？；\n]+[。！？；]?", unit) if s.strip()]
    if len(sents) <= 1:
        step = max(1, max_chars - 60)
        return [unit[i : i + max_chars].strip() for i in range(0, len(unit), step) if unit[i : i + max_chars].strip()]
    out, cur, cur_len = [], [], 0
    for s in sents:
        if cur and cur_len + len(s) > max_chars:
            out.append("".join(cur))
            cur = cur[-overlap_sents:] if overlap_sents > 0 else []
            cur_len = sum(len(x) for x in cur)
        cur.append(s)
        cur_len += len(s)
    if cur:
        out.append("".join(cur))
    return out


def split_with_breadcrumbs(text: str, max_chars: int = 420) -> list[tuple[str, str]]:
    """按标题层级切分，返回 [(section_breadcrumb, chunk_text), ...]。"""
    if not text:
        return []
    units = [u.strip() for u in SPLIT_PAT.split(text) if u.strip()]
    if not units:
        units = [u.strip() for u in text.split("\n\n") if u.strip()]

    results: list[tuple[str, str]] = []
    h1, h2 = "", ""
    buf, buf_sec = "", "正文"

    def flush() -> None:
        nonlocal buf
        if buf:
            results.append((buf_sec, buf))
            buf = ""

    for unit in units:
        first_line = unit.splitlines()[0].strip()
        m_md = MD_HEADING_PAT.match(first_line)
        if m_md:
            lvl, heading_txt = len(m_md.group(1)), m_md.group(2).strip()
            if lvl == 1:
                h1, h2 = heading_txt[:30], ""
            elif lvl == 2:
                h2 = heading_txt[:30]
            if len(unit.splitlines()) == 1:
                flush()
                continue
        elif CN_HEADING_PAT.match(first_line) and len(unit) <= 50:
            h2 = first_line[:30]
            flush()
            continue

        sec_parts = [x for x in (h1, h2) if x]
        sec = " > ".join(sec_parts) if sec_parts else first_line[:24]

        if len(unit) > max_chars:
            flush()
            for sub in _split_long_by_sentence(unit, max_chars=max_chars):
                results.append((sec, sub))
            continue

        if buf and (len(buf) + len(unit) + 1 > max_chars or buf_sec != sec):
            flush()
        if not buf:
            buf, buf_sec = unit, sec
        else:
            buf = f"{buf}\n{unit}"

    flush()
    return results


def extract_doc_outline(title: str, rel_path: str, cleaned_text: str) -> dict:
    """从清洗后的文档中提炼结构化大纲（各级标题 + 每节核心要点摘要）。"""
    sections: list[dict] = []
    cur_heading = "核心内容"
    cur_lines: list[str] = []

    def push_sec() -> None:
        if not cur_lines:
            return
        body = " ".join(cur_lines)
        # 取前 120 字作为该节要点摘要
        summary = body[:120] + ("…" if len(body) > 120 else "")
        sections.append({"heading": cur_heading, "summary": summary, "chars": len(body)})

    for ln in cleaned_text.splitlines():
        s = ln.strip()
        if not s:
            continue
        m_md = MD_HEADING_PAT.match(s)
        if m_md:
            push_sec()
            cur_heading = m_md.group(2).strip()
            cur_lines = []
        elif CN_HEADING_PAT.match(s) and len(s) <= 45:
            push_sec()
            cur_heading = s
            cur_lines = []
        else:
            cur_lines.append(s)
    push_sec()

    return {
        "title": title,
        "source_path": rel_path,
        "total_chars": len(cleaned_text),
        "sections": sections,
    }


def render_outline_markdown(outline_data: dict) -> str:
    """将结构化大纲渲染为易读 Markdown，既方便人看，也直接喂给大模型 + Skill。"""
    lines = [
        f"# 个人复习知识大纲",
        f"- 扫描路径：`{outline_data['source_root']}`",
        f"- 文档总数：{outline_data['doc_count']} 份 | 总字数：{outline_data['total_chars']} 字 | 分块数：{outline_data['chunk_count']} 条",
        f"- 生成时间：{outline_data['generated_at']}",
        "",
    ]
    for i, doc in enumerate(outline_data["documents"], 1):
        lines.append(f"## {i}. {doc['title']}（{doc['total_chars']} 字）")
        lines.append(f"- 文件：`{doc['source_path']}`")
        for sec in doc["sections"]:
            lines.append(f"  - **{sec['heading']}**：{sec['summary']}")
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def ingest_path(target_path: str | Path = NOTES_DIR, max_chars: int = 420) -> dict:
    """
    一键执行：扫描指定本地路径 → 清洗提取 → 分块写入 chunks.json → 提炼大纲写入 outline.json & outline.md。
    """
    root = Path(target_path).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"指定路径不存在：{root}")

    if root.is_file():
        files = [root] if root.suffix.lower() in SUPPORTED_EXTS else []
        base_for_rel = root.parent
    else:
        files = sorted(
            p for p in root.rglob("*")
            if p.is_file()
            and p.suffix.lower() in SUPPORTED_EXTS
            and not any(part.startswith(".") or part == "__pycache__" for part in p.parts)
        )
        base_for_rel = root

    all_chunks: list[dict] = []
    doc_outlines: list[dict] = []
    total_chars = 0

    for doc_idx, path in enumerate(files, 1):
        raw = extract_text_from_file(path)
        cleaned = clean_text(raw)
        if len(cleaned) < 20:
            continue

        rel_path = str(path.relative_to(base_for_rel))
        title = path.stem
        doc_id = f"doc_{doc_idx:03d}_{path.stem}"
        total_chars += len(cleaned)

        doc_outlines.append(extract_doc_outline(title, rel_path, cleaned))

        for c_idx, (section, piece) in enumerate(split_with_breadcrumbs(cleaned, max_chars=max_chars)):
            prefix = f"【笔记：{title} | 章节：{section} | 文件：{rel_path}】\n"
            all_chunks.append(
                {
                    "chunk_id": f"{doc_id}_c{c_idx:03d}",
                    "doc_id": doc_id,
                    "title": title,
                    "source_path": str(path),
                    "rel_path": rel_path,
                    "section": section,
                    "raw_text": piece,
                    "text": f"{prefix}{piece}",
                }
            )

    CHUNKS_FILE.write_text(json.dumps(all_chunks, ensure_ascii=False, indent=2), encoding="utf-8")

    outline_data = {
        "source_root": str(root),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "doc_count": len(doc_outlines),
        "total_chars": total_chars,
        "chunk_count": len(all_chunks),
        "documents": doc_outlines,
    }
    OUTLINE_JSON_FILE.write_text(json.dumps(outline_data, ensure_ascii=False, indent=2), encoding="utf-8")
    OUTLINE_MD_FILE.write_text(render_outline_markdown(outline_data), encoding="utf-8")

    print(
        f"入库完成：{len(doc_outlines)} 份文档（{total_chars} 字）→ "
        f"{len(all_chunks)} 条分块 ({CHUNKS_FILE.name}) + 知识大纲 ({OUTLINE_MD_FILE.name})"
    )
    return outline_data


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="从指定本地路径扫描、清洗、分块并提炼复习知识大纲")
    ap.add_argument("path", nargs="?", default=str(NOTES_DIR), help="本地笔记文件夹或单文件路径")
    ap.add_argument("--max-chars", type=int, default=420, help="单块最大字符数，默认 420")
    args = ap.parse_args()
    ingest_path(args.path, max_chars=args.max_chars)
