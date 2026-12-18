"""解析、分块、建图。原文已经在 data/reg/raw 时不必重新下载。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from knowledge.chunk import chunk_sections
from knowledge.extract_graph import write_graph
from knowledge.parse import parse_all
from knowledge.retrieve import build_faiss
from knowledge.sources import RAW, SOURCES

DATA = ROOT / "data" / "reg"


def fetch() -> None:
    import requests

    RAW.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "Mozilla/5.0 (compatible; research-rag/1.0)", "Accept": "text/html"}
    for src in SOURCES:
        dest = RAW / src["file"]
        resp = requests.get(src["url"], headers=headers, timeout=90)
        resp.raise_for_status()
        if b"framework-paragraph" not in resp.content and src["regulator"] == "BIS" and src["id"] != "d457":
            raise RuntimeError(f"{src['id']} 没有段落正文，可能又跳到了框架壳页面：{resp.url}")
        dest.write_bytes(resp.content)
        print(f"fetched {src['id']} {len(resp.content)} bytes")


def build() -> None:
    sections = parse_all()
    chunks = chunk_sections(sections)
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "sections.jsonl").write_text(
        "\n".join(json.dumps(s, ensure_ascii=False) for s in sections) + "\n",
        encoding="utf-8",
    )
    (DATA / "chunks.json").write_text(
        json.dumps(chunks, ensure_ascii=False),
        encoding="utf-8",
    )
    graph = write_graph(sections)
    vector = build_faiss(chunks)
    print(f"faiss {vector['count']} x {vector['dim']} {vector['describe']}")
    by_src: dict[str, int] = {}
    for sec in sections:
        by_src[sec["source_id"]] = by_src.get(sec["source_id"], 0) + 1
    print(f"sections {len(sections)} chunks {len(chunks)} nodes {graph['nodes']} edges {graph['edges']}")
    for key in sorted(by_src):
        print(f"  {key} {by_src[key]}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    if args.fetch:
        fetch()
    build()


if __name__ == "__main__":
    main()
