"""按题目倒推的关系，用规则从段落里抽。抽不到就没有这条边。"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GRAPH = ROOT / "data" / "reg" / "graph"

# 节点先列全。两个节点都在，中间没有某条边，否证才说得出口。
NODES: list[dict] = [
    {"id": "SA_CREDIT", "name": "Credit risk standardised approach", "group": "SA_CREDIT",
     "aliases": ["信用风险标准法", "credit risk standardised approach", "standardized approach for credit risk"]},
    {"id": "CRE20", "name": "CRE20", "group": "CRE20", "inforce": "2026-11-30", "published": "2026-11-30",
     "aliases": ["CRE20", "cre20"]},
    {"id": "IRB", "name": "Internal ratings-based approach", "group": "IRB",
     "aliases": ["IRB", "内部评级法", "internal ratings-based approach"]},
    {"id": "CRE32", "name": "CRE32 risk components", "group": "CRE32",
     "aliases": ["CRE32", "cre32", "IRB risk components"]},
    {"id": "CRE32_2023", "name": "CRE32 in force 2023-01-01", "group": "CRE32",
     "inforce": "2023-01-01", "published": "2020-03-27",
     "aliases": ["CRE32 2023", "CRE32 in force 2023"]},
    {"id": "CRE32_2028", "name": "CRE32 in force 2028-11-01", "group": "CRE32",
     "inforce": "2028-11-01", "published": "2025-10-28",
     "aliases": ["CRE32 2028", "CRE32 in force 2028"]},
    {"id": "CRE50", "name": "CRE50 counterparty credit risk definitions", "group": "CRE50",
     "inforce": "2019-12-15", "published": "2024-07-05",
     "aliases": ["CRE50", "counterparty credit risk definitions"]},
    {"id": "CCR", "name": "Counterparty credit risk", "group": "CCR",
     "aliases": ["CCR", "交易对手信用风险", "counterparty credit risk"]},
    {"id": "OFF_BALANCE", "name": "Off-balance sheet items", "group": "OFF_BALANCE",
     "aliases": ["表外项目", "off-balance sheet", "off balance sheet"]},
    {"id": "PD", "name": "Probability of default", "group": "PD",
     "aliases": ["PD", "probability of default", "违约概率"]},
    {"id": "LGD", "name": "Loss given default", "group": "LGD",
     "aliases": ["LGD", "loss given default", "违约损失率"]},
    {"id": "EAD", "name": "Exposure at default", "group": "EAD",
     "aliases": ["EAD", "exposure at default", "违约风险暴露"]},
    {"id": "M", "name": "Effective maturity", "group": "M",
     "aliases": ["effective maturity", "有效期限"]},
    {"id": "OSFI_CAR4", "name": "OSFI CAR 2026 Chapter 4", "group": "OSFI_CAR4",
     "inforce": "2026-01-01", "aliases": ["OSFI chapter 4", "OSFI 第4章", "CAR chapter 4"]},
    {"id": "OSFI_CAR5", "name": "OSFI CAR 2026 Chapter 5", "group": "OSFI_CAR5",
     "inforce": "2026-01-01", "aliases": ["OSFI chapter 5", "OSFI 第5章", "CAR chapter 5"]},
    {"id": "FRTB_SA", "name": "FRTB standardised approach", "group": "FRTB_SA",
     "aliases": ["市场风险标准法", "FRTB SA", "MAR20", "sensitivities-based method capital"]},
    {"id": "SBM", "name": "Sensitivities-based method", "group": "SBM",
     "aliases": ["SBM", "sensitivities-based method", "敏感度法"]},
    {"id": "DRC_SA", "name": "Default risk capital under the standardised approach", "group": "DRC_SA",
     "aliases": ["DRC", "default risk capital", "违约风险资本"]},
    {"id": "RRAO", "name": "Residual risk add-on", "group": "RRAO",
     "aliases": ["RRAO", "residual risk add-on", "剩余风险附加"]},
    {"id": "DELTA", "name": "Delta risk", "group": "DELTA", "aliases": ["delta", "delta risk"]},
    {"id": "VEGA", "name": "Vega risk", "group": "VEGA", "aliases": ["vega", "vega risk"]},
    {"id": "CURVATURE", "name": "Curvature risk", "group": "CURVATURE", "aliases": ["curvature", "曲率"]},
    {"id": "IMA", "name": "Internal models approach for market risk", "group": "IMA",
     "aliases": ["IMA", "internal models approach", "市场风险内部模型法"]},
    {"id": "ES", "name": "Expected shortfall", "group": "ES",
     "aliases": ["ES", "expected shortfall", "预期短缺", "预期尾部损失"]},
    {"id": "VAR", "name": "Value-at-risk", "group": "VAR",
     "aliases": ["VaR", "value-at-risk", "风险价值"]},
    {"id": "IMA_DRC", "name": "IMA default risk charge", "group": "IMA_DRC",
     "aliases": ["IMA default risk", "IMA DRC"]},
    {"id": "D457", "name": "BCBS d457 January 2019", "group": "FRTB_DOC",
     "inforce": "2022-01-01", "published": "2019-01-14",
     "aliases": ["d457", "FRTB 2019"]},
    {"id": "FRTB_2016", "name": "January 2016 market risk standard", "group": "FRTB_DOC",
     "inforce": "2016-01-01", "published": "2016-01-01",
     "aliases": ["FRTB 2016", "January 2016 market risk standard"]},
]


def _flat(text: str) -> str:
    return " ".join(
        (text or "").replace("’", "'").replace("‘", "'").replace("–", "-").replace("—", "-").split()
    )


def _blob(sec: dict) -> str:
    return _flat(" ".join([sec.get("title") or "", sec.get("heading") or "", sec.get("text") or ""]))


def _find(sections: list[dict], source_id: str, para_id: str) -> dict:
    for sec in sections:
        if sec["source_id"] == source_id and sec["para_id"] == para_id:
            return sec
    raise KeyError(f"没有段落 {source_id} {para_id}")


def _need(sec: dict, phrases: list[str]) -> str:
    text = _blob(sec)
    missing = [p for p in phrases if p.lower() not in text.lower()]
    if missing:
        raise RuntimeError(f"{sec['source_id']} {sec['para_id']} 缺少 {missing}")
    return text


def _edge(src: str, rel: str, dst: str, sec: dict, quote: str, rule_id: str, **extra) -> dict:
    if _flat(quote).lower() not in _blob(sec).lower():
        raise RuntimeError(f"引文不是 {sec['source_id']} {sec['para_id']} 的子串：{quote[:80]}")
    row = {
        "src": src,
        "rel": rel,
        "dst": dst,
        "source_id": sec["source_id"],
        "para_id": sec["para_id"],
        "url": sec["url"],
        "inforce": sec["inforce"],
        "quote": quote,
        "method": "rule",
        "rule_id": rule_id,
    }
    row.update(extra)
    return row


def _clip(text: str, start: str, end: str | None = None, limit: int = 420) -> str:
    flat = _flat(text)
    low = flat.lower()
    i = low.find(start.lower())
    if i < 0:
        raise RuntimeError(f"引文起点不在段落里：{start}")
    if end:
        j = low.find(end.lower(), i)
        if j < 0:
            snippet = flat[i:i + limit]
        else:
            snippet = flat[i:j + len(end)]
    else:
        snippet = flat[i:i + limit]
    return snippet.strip()


def build_edges(sections: list[dict]) -> list[dict]:
    edges: list[dict] = []

    cre20_1 = _find(sections, "cre20", "20.1")
    t = _need(cre20_1, ["standardised approach", "CRE20", "CRE22"])
    quote = _clip(t, "The first is the standardised approach", "Risk weighted assets")
    edges.append(_edge("CRE20", "PART_OF", "SA_CREDIT", cre20_1, quote, "cre20-part-of-sa"))

    cre20_2 = _find(sections, "cre20", "20.2")
    t = _need(cre20_2, ["internal ratings-based", "CRE30", "CRE36"])
    quote = _clip(t, "The second risk-weighted capital treatment", "CRE36")
    edges.append(_edge("SA_CREDIT", "ALTERNATIVE_TO", "IRB", cre20_2, quote, "cre20-alternative-irb"))

    cre20_94 = _find(sections, "cre20", "20.94")
    t = _need(cre20_94, ["Off-balance sheet items", "credit conversion factors"])
    quote = _clip(t, "Off-balance sheet items will be converted", "commitment means")
    edges.append(_edge("CRE20", "CONVERTS", "OFF_BALANCE", cre20_94, quote, "cre20-ccf"))

    cre32 = _find(sections, "cre32_2023", "32.1")
    t = _need(cre32, ["PD", "LGD", "EAD", "internal ratings-based"])
    quote = _clip(t, "This chapter presents the calculation of the risk components", "CRE31")
    for dst in ("PD", "LGD", "EAD", "M"):
        edges.append(_edge("CRE32", "CALCULATES", dst, cre32, quote, "cre32-calculates"))
    edges.append(_edge("CRE32", "PART_OF", "IRB", cre32, quote, "cre32-part-of-irb"))

    cre50 = _find(sections, "cre50", "50.1") if any(
        s["source_id"] == "cre50" and s["para_id"] == "50.1" for s in sections
    ) else None
    if cre50 is None:
        # 有的版本第一段 id 不是 50.1，退到该来源的第一段，但必须出现 counterparty。
        cre50 = next(s for s in sections if s["source_id"] == "cre50")
    t = _need(cre50, ["counterparty"])
    quote = _clip(t, "Counterparty credit risk (CCR) is the risk that the counterparty", "bilateral risk of loss")
    edges.append(_edge("CRE50", "DEFINES", "CCR", cre50, quote, "cre50-defines-ccr"))

    osfi4 = next(s for s in sections if s["source_id"] == "osfi_car4" and "drawn from the basel" in s["text"].lower())
    t = _need(osfi4, ["drawn from the Basel", "Standardized Approach"])
    quote = _clip(t, "This chapter is drawn from the Basel", "Footnote")
    edges.append(_edge(
        "OSFI_CAR4", "ALIGNS_WITH", "SA_CREDIT", osfi4, quote, "osfi4-aligns-sa",
        quote_basel=edges[0]["quote"],
    ))

    osfi5 = next(
        s for s in sections
        if s["source_id"] == "osfi_car5" and "probability of default (pd)" in s["text"].lower()
        and "exposure at default (ead)" in s["text"].lower()
    )
    t = _need(osfi5, ["probability of default (PD)", "loss given default (LGD)", "exposure at default (EAD)", "effective maturity (M)"])
    quote = _clip(t, "probability of default (PD)", "In some cases")
    for dst in ("PD", "LGD", "EAD", "M"):
        edges.append(_edge("OSFI_CAR5", "REQUIRES", dst, osfi5, quote, "osfi5-requires-components"))

    mar11_7 = _find(sections, "mar11", "11.7")
    t = _need(mar11_7, ["standardised approach", "internal models approach", "MAR20", "MAR30"])
    quote = _clip(t, "a bank may choose between two broad methodologies", "national authorities")
    edges.append(_edge("FRTB_SA", "ALTERNATIVE_TO", "IMA", mar11_7, quote, "mar11-choice"))

    mar11_8 = _find(sections, "mar11", "11.8")
    t = _need(mar11_8, ["uses the IMA", "standardised approach", "all trading desks"])
    quote = _clip(t, "A bank that uses the IMA for any of its trading desks must also calculate the capital requirement under the standardised approach", "eligible for the IMA")
    edges.append(_edge("IMA", "MUST_ALSO_COMPUTE", "FRTB_SA", mar11_8, quote, "mar11-ima-still-sa"))

    mar20 = _find(sections, "mar20", "20.4")
    t = _need(mar20, ["sensitivities-based method", "default risk capital (DRC)", "residual risk add-on (RRAO)"])
    quote = _clip(t, "The standardised approach capital requirement is the simple sum of three components", "residual risk add-on (RRAO)")
    for dst, name in (("SBM", "sensitivities-based method"), ("DRC_SA", "default risk capital (DRC)"), ("RRAO", "residual risk add-on (RRAO)")):
        edges.append(_edge(dst, "COMPONENT_OF", "FRTB_SA", mar20, quote, "mar20-three-components"))

    mar21 = _find(sections, "mar21", "21.1")
    t = _need(mar21, ["delta, vega and curvature"])
    quote = _clip(t, "The sensitivities of financial instruments", "These sensitivities")
    for dst in ("DELTA", "VEGA", "CURVATURE"):
        edges.append(_edge(dst, "COMPONENT_OF", "SBM", mar21, quote, "mar21-three-sensitivities"))

    mar33_3 = _find(sections, "mar33", "33.3")
    t = _need(mar33_3, ["97.5th percentile"])
    quote = _clip(t, "In calculating ES, a bank must use a 97.5th percentile", "confidence level")
    edges.append(_edge("IMA", "MEASURES_WITH", "ES", mar33_3, quote, "mar33-es-percentile", percentile="97.5"))

    mar33_20 = _find(sections, "mar33", "33.20")
    t = _need(mar33_20, ["Default risk must be measured using a value-at-risk"])
    quote = _clip(t, "Default risk must be measured using a value-at-risk (VaR) model", "systematic risk factors")
    edges.append(_edge("IMA_DRC", "USES", "VAR", mar33_20, quote, "mar33-drc-var"))

    d457 = next(s for s in sections if s["source_id"] == "d457")
    t = _need(d457, ["replaces", "January 2016", "1 January 2022"])
    quote = _clip(t, "replaces", "January 2016")
    edges.append(_edge(
        "D457", "REPLACES", "FRTB_2016", d457, quote, "d457-replaces-2016",
        effective="2022-01-01",
    ))

    # 版本边的依据是 BIS 版本 URL，两页标题相同、生效日不同。
    left = next(s for s in SOURCES_META("cre32_2023"))
    right = next(s for s in SOURCES_META("cre32_2028"))
    if left["title"].split(" in force")[0] != right["title"].split(" in force")[0] and "risk components" not in left["title"].lower():
        raise RuntimeError("CRE32 两个版本标题对不上，不建 SUPERSEDES")
    edges.append({
        "src": "CRE32_2028",
        "rel": "SUPERSEDES",
        "dst": "CRE32_2023",
        "source_id": "cre32_2028",
        "para_id": "",
        "url": right["url"],
        "inforce": right["inforce"],
        "quote": right["url"],
        "method": "bis-version-url",
        "rule_id": "cre32-version",
        "also_url": left["url"],
    })
    return edges


def SOURCES_META(source_id: str):
    from knowledge.sources import SOURCES
    for src in SOURCES:
        if src["id"] == source_id:
            yield src


def write_graph(sections: list[dict], graph_dir: Path = GRAPH) -> dict:
    edges = build_edges(sections)
    used = {e["src"] for e in edges} | {e["dst"] for e in edges}
    # 否证要问到的节点即使没有某条边，也必须在图里。上面的边已经覆盖全部目录节点。
    missing_nodes = [n["id"] for n in NODES if n["id"] not in used]
    if missing_nodes:
        raise RuntimeError(f"这些节点没有任何边，否证时无法解析：{missing_nodes}")
    graph_dir.mkdir(parents=True, exist_ok=True)
    (graph_dir / "nodes.jsonl").write_text(
        "\n".join(json.dumps(n, ensure_ascii=False) for n in NODES) + "\n",
        encoding="utf-8",
    )
    (graph_dir / "edges.jsonl").write_text(
        "\n".join(json.dumps(e, ensure_ascii=False) for e in edges) + "\n",
        encoding="utf-8",
    )
    return {"nodes": len(NODES), "edges": len(edges)}
