"""阶段 2：政务文本预处理修复、扫描件路由标记与层级语义分块（含父级章节面包屑 + 句末边界切分）。"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import CHUNKS_FILE, RAW_DIR

CHAPTER_PAT = re.compile(r"^(?:第[一二三四五六七八九十百千万零\d]+[章节]|#{1,3}\s|[一二三四五六七八九十]+、)")
CLAUSE_PAT = re.compile(
    r"(?=(?:^|\n)(?:第[一二三四五六七八九十百千万零\d]+[章节条款]|#{1,4}\s|[一二三四五六七八九十]+、|（[一二三四五六七八九十\d]+）))"
)


def repair_broken_text(text: str) -> str:
    """修复 PDF/网页复制导致的跨行断裂数字/比例/金额与中文断字。"""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"(\d+[.%％/／-]?)\s*\n\s*([0-9一二三四五六七八九十百千万亿%％元])", r"\1\2", text)
    lines = text.splitlines()
    heading_pat = re.compile(
        r"^(?:第[一二三四五六七八九十百千万零\d]+[章节条款]|#{1,4}\s|[一二三四五六七八九十]+、|（[一二三四五六七八九十\d]+）)"
    )
    merged: list[str] = []
    for line in lines:
        s = line.strip()
        if not s:
            merged.append("")
            continue
        if (
            merged
            and merged[-1]
            and not heading_pat.match(s)
            and not heading_pat.match(merged[-1])
            and not re.search(r"[。！？；：:]$", merged[-1])
            and re.match(r"^[\u4e00-\u9fa5%％\d]", s)
        ):
            merged[-1] += s
        else:
            merged.append(s)
    text = "\n".join(merged)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def route_document_type(text: str, min_text_len: int = 80) -> str:
    """扫描件 / 低文本密度路由标记。"""
    return "SCAN_OR_LOW_TEXT" if len(re.sub(r"\s+", "", text)) < min_text_len else "TEXT_NATIVE"


def _split_long_unit_by_sentence(unit: str, max_chars: int = 380, overlap_sentences: int = 1) -> list[str]:
    """超长单条按中文句末标点（。！？；）边界切分并保留相邻句重叠，避免拦腰截断句子或数字。"""
    sentences = [s.strip() for s in re.findall(r"[^。！？；\n]+[。！？；]?", unit) if s.strip()]
    if len(sentences) <= 1:
        step = max(1, max_chars - 60)
        return [unit[i : i + max_chars].strip() for i in range(0, len(unit), step) if unit[i : i + max_chars].strip()]

    pieces: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for sent in sentences:
        if cur and cur_len + len(sent) > max_chars:
            pieces.append("".join(cur))
            cur = cur[-overlap_sentences:] if overlap_sentences > 0 else []
            cur_len = sum(len(x) for x in cur)
        cur.append(sent)
        cur_len += len(sent)
    if cur:
        pieces.append("".join(cur))
    return pieces


def split_semantic_hierarchy(text: str, max_chars: int = 380) -> list[tuple[str, str]]:
    """
    按法规章节/条款层级语义切分，返回 [(section_breadcrumb, chunk_text), ...]。
    维护当前父级章节标题，确保每条分块都携带「章 > 条」完整上下文面包屑。
    """
    if not text:
        return []
    units = [u.strip() for u in CLAUSE_PAT.split(text) if u.strip()]
    if not units:
        units = [u.strip() for u in text.split("\n\n") if u.strip()]

    results: list[tuple[str, str]] = []
    current_chapter = "正文"
    buf = ""
    buf_section = "正文"

    def flush() -> None:
        nonlocal buf
        if buf:
            results.append((buf_section, buf))
            buf = ""

    for unit in units:
        first_line = unit.splitlines()[0].strip()
        # 遇到新的章/一级标题时先落盘前一块，并更新父级章节上下文
        if CHAPTER_PAT.match(first_line) and len(unit) <= 60:
            flush()
            current_chapter = first_line[:36]
            continue

        clause_head = first_line[:24]
        section = (
            f"{current_chapter} > {clause_head}"
            if current_chapter != "正文" and clause_head != current_chapter
            else clause_head
        )

        if len(unit) > max_chars:
            flush()
            for sub_piece in _split_long_unit_by_sentence(unit, max_chars=max_chars):
                results.append((section, sub_piece))
            continue

        if buf and (len(buf) + len(unit) + 1 > max_chars or not buf_section.startswith(current_chapter)):
            flush()

        if not buf:
            buf = unit
            buf_section = section
        else:
            buf = f"{buf}\n{unit}"

    flush()
    return results


def build_local_chunks(raw_dir: Path = RAW_DIR, out_file: Path = CHUNKS_FILE) -> list[dict]:
    """扫描 data/raw/ 下的政策文件并生成带元数据前缀与章节面包屑的 data/chunks/chunks.json。"""
    all_chunks: list[dict] = []
    for path in sorted(raw_dir.iterdir()):
        if not path.is_file():
            continue
        if path.suffix.lower() == ".json":
            raw_obj = json.loads(path.read_text(encoding="utf-8"))
            doc_id = raw_obj.get("doc_id", path.stem)
            title = raw_obj.get("title", path.stem)
            source_url = raw_obj.get("source_url", "")
            status = raw_obj.get("status", "ACTIVE")
            raw_content = raw_obj.get("content", "")
        elif path.suffix.lower() in (".txt", ".md"):
            doc_id, title, source_url, status = path.stem, path.stem, "", "ACTIVE"
            raw_content = path.read_text(encoding="utf-8")
        else:
            continue

        doc_route = route_document_type(raw_content)
        repaired = repair_broken_text(raw_content)
        for idx, (section, piece) in enumerate(split_semantic_hierarchy(repaired)):
            prefix = f"【来源文档：{title} | 章节：{section} | 状态：{status} | 路由：{doc_route}】\n"
            all_chunks.append(
                {
                    "chunk_id": f"{doc_id}_chunk_{idx:03d}",
                    "doc_id": doc_id,
                    "title": title,
                    "source_url": source_url,
                    "status": status,
                    "doc_route": doc_route,
                    "section": section,
                    "raw_text": piece,
                    "text": f"{prefix}{piece}",
                }
            )

    out_file.write_text(json.dumps(all_chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"分块完成，共 {len(all_chunks)} 条 -> {out_file}")
    return all_chunks


if __name__ == "__main__":
    build_local_chunks()
