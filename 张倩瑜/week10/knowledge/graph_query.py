"""内存图。多跳、组件全集、版本时间、以及「这条边在不在」。"""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path

SYMMETRIC = {"ALTERNATIVE_TO"}


class GraphQA:
    def __init__(self, graph_dir: Path):
        graph_dir = Path(graph_dir)
        self.nodes: dict[str, dict] = {}
        for line in (graph_dir / "nodes.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                node = json.loads(line)
                self.nodes[node["id"]] = node
        self.edges = [
            json.loads(line)
            for line in (graph_dir / "edges.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.out: dict[str, list[dict]] = {}
        self.into: dict[str, list[dict]] = {}
        for edge in self.edges:
            self.out.setdefault(edge["src"], []).append(edge)
            self.into.setdefault(edge["dst"], []).append(edge)
        self.alias: dict[str, list[str]] = {}
        for nid, node in self.nodes.items():
            keys = {nid, node.get("name", "")}
            keys.update(node.get("aliases") or [])
            for key in keys:
                norm = _norm(key)
                if norm:
                    self.alias.setdefault(norm, []).append(nid)

    def resolve(self, name: str) -> tuple[str | None, list[str]]:
        key = _norm(name)
        if not key:
            return None, []
        hits = list(dict.fromkeys(self.alias.get(key, [])))
        if len(hits) == 1:
            return hits[0], hits
        if len(hits) > 1:
            return None, hits
        return None, []

    def node_ids(self) -> list[str]:
        return sorted(self.nodes)

    def chain(self, start: str, goal: str, max_depth: int = 4) -> dict:
        a, a_hits = self.resolve(start)
        b, b_hits = self.resolve(goal)
        if a is None or b is None:
            return {"ok": False, "kind": "bad_name", "start_hits": a_hits, "goal_hits": b_hits}
        if a == b:
            return {"ok": True, "paths": []}
        found: list[list[dict]] = []
        queue = deque([(a, [])])
        while queue and len(found) < 6:
            node, path = queue.popleft()
            if len(path) >= max_depth:
                continue
            seen = {node} | {e["src"] for e in path} | {e["dst"] for e in path}
            hops = self.out.get(node, []) + self.into.get(node, [])
            for edge in hops:
                other = edge["dst"] if edge["src"] == node else edge["src"]
                if other in seen:
                    continue
                nxt = path + [edge]
                if other == b:
                    found.append(nxt)
                    continue
                queue.append((other, nxt))
        found.sort(key=len)
        return {"ok": True, "paths": found, "start": a, "goal": b}

    def components(self, node: str, rel: str = "COMPONENT_OF") -> dict:
        nid, hits = self.resolve(node)
        if nid is None:
            return {"ok": False, "kind": "bad_name", "hits": hits}
        incoming = [e for e in self.into.get(nid, []) if e["rel"] == rel]
        outgoing = [e for e in self.out.get(nid, []) if e["rel"] == rel]
        rows = incoming or outgoing
        direction = "incoming" if incoming else "outgoing"
        return {"ok": True, "node": nid, "rel": rel, "direction": direction, "edges": rows}

    def timeline(self, node: str, as_of: str) -> dict:
        nid, hits = self.resolve(node)
        if nid is None:
            return {"ok": False, "kind": "bad_name", "hits": hits}
        group = (self.nodes[nid].get("group") or nid)
        members = [i for i, n in self.nodes.items() if n.get("group") == group or i == nid]
        member_set = set(members)
        edges = [
            e for e in self.edges
            if e["rel"] in {"SUPERSEDES", "REPLACES"}
            and (e["src"] in member_set or e["dst"] in member_set)
        ]
        replaced: dict[str, str] = {}
        for edge in edges:
            src_inforce = self.nodes.get(edge["src"], {}).get("inforce") or "9999-99-99"
            if src_inforce <= as_of:
                replaced[edge["dst"]] = edge["src"]
        versions = []
        for mid in members:
            info = self.nodes[mid]
            inforce = info.get("inforce") or ""
            if not inforce:
                continue
            if inforce > as_of:
                status = "scheduled"
            elif mid in replaced:
                status = "replaced"
            else:
                status = "in_force"
            versions.append({
                "id": mid,
                "inforce": inforce,
                "published": info.get("published") or "",
                "status": status,
                "replaced_by": replaced.get(mid, ""),
            })
        versions.sort(key=lambda v: v["inforce"])
        return {"ok": True, "node": nid, "group": group, "as_of": as_of, "versions": versions, "edges": edges}

    def exists(self, src: str, dst: str, rel: str) -> dict:
        a, a_hits = self.resolve(src)
        b, b_hits = self.resolve(dst)
        if a is None or b is None:
            return {"ok": False, "kind": "bad_name", "src_hits": a_hits, "dst_hits": b_hits}
        rel = (rel or "").strip().upper()
        found = [e for e in self.out.get(a, []) if e["dst"] == b and e["rel"] == rel]
        if rel in SYMMETRIC:
            found += [e for e in self.out.get(b, []) if e["dst"] == a and e["rel"] == rel]
        return {"ok": True, "src": a, "dst": b, "rel": rel, "edges": found, "absent": not found}


def _norm(name: str) -> str:
    return " ".join((name or "").strip().lower().replace("–", "-").replace("—", "-").split())
