"""图题评测。否证题同时给检索的第一条，说明检索给不出「没有」。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.kg import get_graph
from tools.rag import get_retriever

QUESTIONS = Path(__file__).parent / "questions_graph.json"


def _names(result: dict) -> set[str]:
    node = result["node"]
    names = set()
    for edge in result["edges"]:
        names.add(edge["src"] if edge["dst"] == node else edge["dst"])
    return names


def grade(question: dict, g) -> tuple[bool, str]:
    kind = question["kind"]
    args = question["args"]
    if kind == "chain":
        result = g.chain(args["start"], args["goal"])
        if not result["ok"] or not result["paths"]:
            return False, "无路径"
        blob = " ".join(
            f"{e['src']} {e['rel']} {e['dst']}"
            for path in result["paths"]
            for e in path
        )
        missing = [n for n in question["need_nodes"] if n not in blob]
        missing += [r for r in question.get("need_rels", []) if r not in blob]
        return (not missing), ("缺 " + ",".join(missing) if missing else result["paths"][0][0]["src"])
    if kind == "components":
        result = g.components(args["node"], args.get("rel", "COMPONENT_OF"))
        if not result["ok"]:
            return False, "解析失败"
        got = _names(result)
        expect = set(question["expect_set"])
        return got == expect, " ".join(sorted(got))
    if kind == "timeline":
        result = g.timeline(args["node"], args.get("as_of", "2026-12-18"))
        if not result["ok"]:
            return False, "解析失败"
        status = {v["id"]: v["status"] for v in result["versions"]}
        bad = [f"{k}:{status.get(k)}" for k, v in question["expect_status"].items() if status.get(k) != v]
        return (not bad), " ".join(f"{k}={v}" for k, v in status.items())
    if kind == "exists":
        result = g.exists(args["src"], args["dst"], args["rel"])
        if not result["ok"]:
            return False, "解析失败"
        return result["absent"] == question["absent"], "absent" if result["absent"] else "present"
    return False, kind


def main() -> int:
    g = get_graph()
    retriever = get_retriever()
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    ok_n = 0
    print(f"{'id':<18} {'graph':<6} detail")
    for question in questions:
        ok, detail = grade(question, g)
        ok_n += int(ok)
        print(f"{question['id']:<18} {'Y' if ok else 'n':<6} {detail}")
        if question["kind"] == "exists" and question["absent"]:
            query = " ".join([question["args"]["src"], question["args"]["dst"], question["args"]["rel"]])
            hits = retriever.search(query, top_k=1, as_of="2026-12-18")
            top = hits[0]["chunk_id"] if hits else "空"
            print(f"{'':<18} {'rag':<6} 否证题检索仍返回 {top}，不能当成「没有」")
    print("---")
    print(f"graph {ok_n}/{len(questions)}")
    return 0 if ok_n == len(questions) else 1


if __name__ == "__main__":
    raise SystemExit(main())
