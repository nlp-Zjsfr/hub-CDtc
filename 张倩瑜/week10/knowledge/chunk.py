"""段落再切块。表格按行切，并在每段重复表头。"""

from __future__ import annotations

import re

_SENT = re.compile(r"(?<=[a-zA-Z\)])\.\s+")


def _split_prose(text: str, limit: int = 1400) -> list[str]:
    text = text.strip()
    if len(text) <= limit:
        return [text] if text else []
    parts = _SENT.split(text)
    out: list[str] = []
    buf = ""
    for i, part in enumerate(parts):
        piece = part if i == len(parts) - 1 or part.endswith(".") else part + "."
        if buf and len(buf) + len(piece) + 1 > limit:
            out.append(buf.strip())
            buf = piece
        else:
            buf = (buf + " " + piece).strip()
    if buf.strip():
        out.append(buf.strip())
    return out


def _split_table(lines: list[str], width: int = 20) -> list[str]:
    if not lines:
        return []
    header, body = lines[0], lines[1:]
    if len(body) <= width:
        return ["\n".join(lines)]
    n = (len(body) + width - 1) // width
    chunks = []
    for i in range(n):
        seg = body[i * width : (i + 1) * width]
        label = f"（续表 {i + 1}/{n}）\n" if n > 1 else ""
        chunks.append(label + header + "\n" + "\n".join(seg))
    return chunks


def chunk_sections(sections: list[dict]) -> list[dict]:
    chunks: list[dict] = []
    for sec in sections:
        lines = [ln for ln in sec["text"].split("\n") if ln.strip()]
        prose = [ln for ln in lines if " | " not in ln]
        table = [ln for ln in lines if " | " in ln]
        pieces = _split_prose("\n".join(prose)) + _split_table(table)
        if not pieces:
            continue
        for i, piece in enumerate(pieces, start=1):
            para = sec["para_id"]
            prefix = f"【{sec['source_id']} {para}】 {sec['heading']}\n"
            chunks.append({
                "chunk_id": f"{sec['source_id']}:{para}:{i}",
                "source_id": sec["source_id"],
                "regulator": sec["regulator"],
                "family": sec["family"],
                "inforce": sec["inforce"],
                "published": sec["published"],
                "title": sec["title"],
                "url": sec["url"],
                "para_id": para,
                "heading": sec["heading"],
                "part": i,
                "parts": len(pieces),
                "text": prefix + piece,
            })
    return chunks
