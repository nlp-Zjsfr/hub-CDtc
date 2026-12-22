"""关系图查询。多跳、组件全集、版本、以及某条边在不在。"""

from __future__ import annotations

import time
from pathlib import Path

from tools import messages

ROOT = Path(__file__).resolve().parents[1]
GRAPH = ROOT / "data" / "reg" / "graph"
_GRAPH = None


def get_graph():
    global _GRAPH
    if _GRAPH is None:
        from knowledge.graph_query import GraphQA
        _GRAPH = GraphQA(GRAPH)
    return _GRAPH


def _fmt_edge(edge: dict) -> str:
    quote = " ".join((edge.get("quote") or "").split())
    if len(quote) > 280:
        quote = quote[:280] + "…"
    extra = ""
    if edge.get("percentile"):
        extra += f" 分位 {edge['percentile']}"
    if edge.get("effective"):
        extra += f" 生效 {edge['effective']}"
    return (
        f"{edge['src']} -[{edge['rel']}]-> {edge['dst']}{extra}\n"
        f"   依据 {edge.get('source_id', '')} {edge.get('para_id', '')} {edge.get('url', '')}\n"
        f"   「{quote}」\n"
        f"   抽法 {edge.get('method')} / {edge.get('rule_id')}"
    )


def _bad_name(who: str, hits: list[str], g) -> dict:
    sample = "、".join(g.node_ids()[:12])
    why = f"「{who}」对应到多个节点：{hits}。" if hits else f"「{who}」不在图的节点里。"
    return {
        "ok": False,
        "error_type": "exec_error",
        "content": messages.fail_block(
            "图谱", f"无法唯一解析「{who}」。", why,
            [f"改用节点 id，例如 {sample}", "不要把这个解析失败写成「关系不存在」"],
        ),
    }


def query_graph(args: dict) -> dict:
    started = time.perf_counter()
    op = (args.get("op") or "").strip().lower()
    as_of = (args.get("as_of") or "2026-12-18").strip()
    try:
        g = get_graph()
    except FileNotFoundError as exc:
        return {
            "ok": False,
            "error_type": "exec_error",
            "content": messages.fail_block("图谱", "图文件不存在。", str(exc), ["运行 python knowledge/build.py"]),
        }

    if op == "chain":
        start, goal = (args.get("start") or "").strip(), (args.get("goal") or "").strip()
        if not start or not goal:
            return _fail_args("chain 需要 start 和 goal。", '{"op":"chain","start":"OSFI chapter 5","goal":"CRE32"}')
        result = g.chain(start, goal)
        if not result["ok"]:
            if len(result["start_hits"]) != 1:
                payload = _bad_name(start, result["start_hits"], g)
            else:
                payload = _bad_name(goal, result["goal_hits"], g)
            payload["latency_ms"] = _ms(started)
            return payload
        paths = result["paths"]
        if not paths:
            return {
                "ok": True,
                "error_type": "empty",
                "latency_ms": _ms(started),
                "content": messages.empty_block(
                    "图谱", f"{result['start']} 到 {result['goal']} 的路径",
                    ["四跳以内没有连通"],
                    ["换一个更近的目标节点", "不要自己补中间边"],
                ),
            }
        lines = [f"路径 {i}：" + " | ".join(f"{e['src']}-[{e['rel']}]->{e['dst']}" for e in path) for i, path in enumerate(paths, 1)]
        lines.append("边上的原文：")
        seen = set()
        for path in paths[:2]:
            for edge in path:
                key = (edge["src"], edge["rel"], edge["dst"])
                if key in seen:
                    continue
                seen.add(key)
                lines.append(_fmt_edge(edge))
        return _ok(f"{result['start']} → {result['goal']} 共 {len(paths)} 条路径。", lines, started)

    if op == "components":
        node = (args.get("node") or "").strip()
        rel = (args.get("rel") or "COMPONENT_OF").strip().upper()
        if not node:
            return _fail_args("components 需要 node。", '{"op":"components","node":"FRTB SA"}')
        result = g.components(node, rel)
        if not result["ok"]:
            return {**_bad_name(node, result["hits"], g), "latency_ms": _ms(started)}
        rows = result["edges"]
        if not rows:
            return {
                "ok": True,
                "error_type": "empty",
                "latency_ms": _ms(started),
                "content": messages.empty_block(
                    "图谱", f"{result['node']} 上的 {rel}",
                    ["这个关系下没有组件"],
                    ["IRB 的四个风险成分用 rel=CALCULATES、node=CRE32", "市场风险标准法的三块用默认 COMPONENT_OF、node=FRTB SA"],
                ),
            }
        names = []
        for edge in rows:
            names.append(edge["src"] if edge["dst"] == result["node"] else edge["dst"])
        lines = [f"共 {len(rows)} 个，方向 {result['direction']}：{'、'.join(names)}"]
        lines.extend(_fmt_edge(edge) for edge in rows)
        return _ok(f"{result['node']} 的 {rel} 全集。", lines, started)

    if op == "timeline":
        node = (args.get("node") or "").strip()
        if not node:
            return _fail_args("timeline 需要 node。", '{"op":"timeline","node":"CRE32","as_of":"2026-12-18"}')
        result = g.timeline(node, as_of)
        if not result["ok"]:
            return {**_bad_name(node, result["hits"], g), "latency_ms": _ms(started)}
        if not result["versions"] and not result["edges"]:
            return {
                "ok": True,
                "error_type": "empty",
                "latency_ms": _ms(started),
                "content": messages.empty_block(
                    "图谱", f"{result['node']} 的版本",
                    ["这个节点没有生效日，也没有 REPLACES / SUPERSEDES"],
                    ["问 CRE32 或 d457"],
                ),
            }
        lines = [f"比较日 {as_of}。"]
        for ver in result["versions"]:
            lines.append(f"- {ver['id']} 生效 {ver['inforce']} 发布 {ver['published']} 状态 {ver['status']} {ver['replaced_by']}")
        lines.extend(_fmt_edge(edge) for edge in result["edges"])
        return _ok(f"{result['node']} 的版本。", lines, started)

    if op == "exists":
        src, dst, rel = (args.get("src") or "").strip(), (args.get("dst") or "").strip(), (args.get("rel") or "").strip()
        if not src or not dst or not rel:
            return _fail_args(
                "exists 需要 src、dst、rel。",
                '{"op":"exists","src":"CRE20","dst":"PD","rel":"REQUIRES"}',
            )
        result = g.exists(src, dst, rel)
        if not result["ok"]:
            if len(result["src_hits"]) != 1:
                payload = _bad_name(src, result["src_hits"], g)
            else:
                payload = _bad_name(dst, result["dst_hits"], g)
            payload["latency_ms"] = _ms(started)
            return payload
        if result["absent"]:
            return {
                "ok": True,
                "error_type": None,
                "latency_ms": _ms(started),
                "data": result,
                "content": messages.ok_block(
                    "图谱",
                    f"没有这条边：{result['src']} -[{result['rel']}]-> {result['dst']}。",
                    [
                        "这是关系图里的否证：这两个节点都在，但这条关系没有被规则抽出来。",
                        "它只覆盖已定义的那几类关系，不能改写成「两个词在原文里从未同时出现」。",
                        "要核对原文措辞，再调 search_regulation。",
                    ],
                    "规则图。absent=true。",
                ),
            }
        lines = [_fmt_edge(edge) for edge in result["edges"]]
        return _ok(f"有这条边：{result['src']} -[{result['rel']}]-> {result['dst']}。", lines, started)

    return _fail_args(
        f"不认识的 op：{op or '空'}。",
        "op 只能是 chain、components、timeline、exists",
    )


def _ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)


def _ok(headline: str, lines: list[str], started: float) -> dict:
    return {
        "ok": True,
        "error_type": None,
        "latency_ms": _ms(started),
        "content": messages.ok_block("图谱", headline, lines, "data/reg/graph。每条边带 url 和抽法。"),
    }


def _fail_args(why: str, example: str) -> dict:
    return {
        "ok": False,
        "error_type": "exec_error",
        "content": messages.fail_block("图谱", "参数不够。", why, [f"示例：{example}"]),
    }
