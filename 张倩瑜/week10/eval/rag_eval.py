"""检索层评测。不调用对话模型。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.rag import get_retriever

QUESTIONS = Path(__file__).parent / "questions_rag.json"


def hit(question: dict, mode: str) -> tuple[bool, str]:
    retriever = get_retriever()
    hits = retriever.search(
        question["query"],
        top_k=5,
        mode=mode,
        regulator=question.get("regulator") or "",
        family=question.get("family") or "",
        as_of="2026-12-18",
    )
    for item in hits:
        text = item["text"].lower()
        source_ok = item["source_id"] == question["expect_source"]
        para = question.get("expect_para")
        para_ok = (not para) or item["para_id"] == para
        phrase_ok = question["phrase"].lower() in text
        if source_ok and para_ok and phrase_ok:
            return True, item["chunk_id"]
    top = hits[0]["chunk_id"] if hits else "空"
    return False, top


def main() -> int:
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    print(f"{'id':<12} {'vector':<8} {'bm25':<8} {'hybrid':<8} top")
    scores = {mode: 0 for mode in ("vector", "bm25", "hybrid")}
    for question in questions:
        cells = []
        tops = []
        for mode in ("vector", "bm25", "hybrid"):
            ok, top = hit(question, mode)
            scores[mode] += int(ok)
            cells.append("Y" if ok else "n")
            tops.append(top)
        print(f"{question['id']:<12} {cells[0]:<8} {cells[1]:<8} {cells[2]:<8} {tops[2]}")
    n = len(questions)
    print("---")
    for mode, got in scores.items():
        print(f"{mode} Hit@5 {got}/{n} = {got / n:.0%}")
    return 0 if scores["hybrid"] == n else 1


if __name__ == "__main__":
    raise SystemExit(main())
