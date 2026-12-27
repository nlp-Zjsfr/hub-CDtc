"""时间窗过滤、去重、分类与排序：纯函数，不联网、不读写文件。"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

_MIN_DT = datetime.min.replace(tzinfo=timezone.utc)

TRACKING_PARAMS = {
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content", "utm_id",
    "fbclid", "gclid", "dclid", "msclkid", "mc_cid", "mc_eid", "igshid", "yclid",
}
_PUNCT_RE = re.compile(r"[\W_]+", re.UNICODE)

CATEGORY_ORDER = [
    ("model_product", "模型与产品"),
    ("funding_business", "融资与商业"),
    ("policy_safety", "政策、监管与安全"),
    ("research", "研究与论文"),
    ("industry_other", "行业动态"),
]
CATEGORY_LABELS = dict(CATEGORY_ORDER)

# 关键词顺序 = 分类优先级：先看融资/政策，再看研究，最后才是产品发布
_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("funding_business", (
        "funding", "fundraise", "fundraising", "raises", "raised", "valuation", "acquires",
        "acquisition", "merger", "ipo", "invests", "investment", "revenue", "partnership",
        "融资", "收购", "并购", "估值", "投资", "营收", "合作", "上市", "亿元", "亿美元",
    )),
    ("policy_safety", (
        "regulation", "regulator", "regulators", "policy", "law", "lawsuit", "court", "ban",
        "banned", "safety", "security", "privacy", "copyright", "antitrust", "investigation",
        "probe", "fine", "fined", "senate", "congress", "parliament", "bill", "guardrail",
        "guardrails", "export control", "export controls", "white house",
        "监管", "政策", "法规", "诉讼", "安全", "隐私", "版权",
        "反垄断", "调查", "禁令", "处罚", "国会", "白宫", "法案",
    )),
    ("research", (
        "arxiv", "paper", "papers", "research", "researchers", "study", "benchmark",
        "dataset", "论文", "研究", "基准", "数据集", "实验",
    )),
    ("model_product", (
        "launch", "launches", "launched", "release", "releases", "released", "unveil",
        "unveils", "announce", "announces", "introduce", "introduces", "model", "models",
        "gpt", "claude", "gemini", "llama", "qwen", "deepseek", "open-source", "open source",
        "api", "agent", "agents", "assistant", "chatbot", "update", "version",
        "发布", "上线", "开源", "模型", "大模型", "推出", "更新", "版本", "智能体",
    )),
]
_ASCII_TERM_RE: dict[str, re.Pattern] = {}


def _hit(text: str, term: str) -> bool:
    """中文子串匹配；英文按单词边界匹配（避免 capital 命中 api）。"""
    if term.isascii():
        pat = _ASCII_TERM_RE.get(term)
        if pat is None:
            pat = re.compile(r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9])")
            _ASCII_TERM_RE[term] = pat
        return pat.search(text) is not None
    return term in text


def classify(item: dict) -> str:
    """把条目归到五个分类之一；来源 kind=research 的直接归「研究与论文」。"""
    if item.get("kind") == "research":
        return "research"
    text = f"{item.get('title', '')} {item.get('summary', '')}".lower()
    for category, terms in _KEYWORDS:
        if any(_hit(text, t) for t in terms):
            return category
    return "industry_other"


def filter_window(items: list[dict], start: datetime, end: datetime) -> tuple[list[dict], dict]:
    """保留 published ∈ [start, end] 的条目；返回 (保留列表, 剔除计数)。"""
    kept: list[dict] = []
    stats = {"undated": 0, "too_old": 0, "too_new": 0}
    for item in items:
        dt = item.get("published")
        if dt is None:
            stats["undated"] += 1
        elif dt < start:
            stats["too_old"] += 1
        elif dt > end:
            stats["too_new"] += 1
        else:
            kept.append(item)
    return kept, stats


def canonical_url(url: str) -> str:
    """归一化链接：去跟踪参数、去 fragment、去末尾斜杠、scheme/host 小写。"""
    url = (url or "").strip()
    if not url:
        return ""
    try:
        parts = urlsplit(url)
    except ValueError:
        return url
    query = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True)
             if k.lower() not in TRACKING_PARAMS]
    path = parts.path.rstrip("/") or "/"
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), path, urlencode(query), ""))


def normalize_title(title: str) -> str:
    """标题归一化：小写 + 去掉标点空白。"""
    return _PUNCT_RE.sub("", (title or "").lower())


def _rank_key(item: dict) -> tuple:
    """排序键：来源权重高的在前，同权重发布时间新的在前。"""
    dt = item.get("published") or _MIN_DT
    return (-int(item.get("weight", 0)), -dt.timestamp())


def dedupe(items: list[dict]) -> tuple[list[dict], int]:
    """同链接或同归一化标题合并；主条目取权重高、发布时间早的，其余来源记入 also。"""
    ordered = sorted(
        items,
        key=lambda x: (-int(x.get("weight", 0)), x.get("published") or _MIN_DT),
    )
    by_url: dict[str, dict] = {}
    by_title: dict[str, dict] = {}
    out: list[dict] = []
    for item in ordered:
        cu = canonical_url(item.get("url", ""))
        nt = normalize_title(item.get("title", ""))
        primary = by_url.get(cu) if cu else None
        if primary is None and nt:
            primary = by_title.get(nt)
        if primary is not None:
            also = primary.setdefault("also", [])
            if item.get("source") != primary.get("source") and item.get("source") not in also:
                also.append(item.get("source", ""))
            # 把重复条目的链接/标题也登记到主条目，避免链式重复漏掉
            if cu:
                by_url.setdefault(cu, primary)
            if nt:
                by_title.setdefault(nt, primary)
            continue
        item = dict(item)
        item["also"] = []
        out.append(item)
        if cu:
            by_url[cu] = item
        if nt:
            by_title[nt] = item
    return out, len(items) - len(out)


def group_by_category(items: list[dict]) -> dict[str, list[dict]]:
    """分类并排序，返回按固定分类顺序的 dict；同时给每个条目写入 category 字段。"""
    grouped: dict[str, list[dict]] = {key: [] for key, _ in CATEGORY_ORDER}
    for item in items:
        cat = classify(item)
        item["category"] = cat
        grouped[cat].append(item)
    for bucket in grouped.values():
        bucket.sort(key=_rank_key)
    return grouped


def pick_highlights(items: list[dict], n: int = 5) -> list[dict]:
    """重点速览：按来源权重降序、发布时间降序取前 n 条。"""
    return sorted(items, key=_rank_key)[:n]


def limit_per_source(
    items: list[dict],
    default_limit: int,
    overrides: dict[str, int] | None = None,
) -> tuple[list[dict], int]:
    """每个源最多保留 N 条窗口内条目（时间新的优先），防止高频 feed 刷屏。"""
    overrides = overrides or {}
    buckets: dict[str, list[dict]] = {}
    for item in items:
        buckets.setdefault(item.get("source_id", ""), []).append(item)

    kept: list[dict] = []
    dropped = 0
    for src_id, bucket in buckets.items():
        limit = max(0, int(overrides.get(src_id, default_limit)))
        bucket.sort(key=lambda x: x.get("published") or _MIN_DT, reverse=True)
        kept.extend(bucket[:limit])
        dropped += max(0, len(bucket) - limit)
    return kept, dropped
