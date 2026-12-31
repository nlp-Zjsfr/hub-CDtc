"""
工具注册表（沿用 week11作业/tools/registry.py 的写法）。

一处定义 schema，循环只通过 Provider 拿工具。这里的 Provider 是**基础工具层**：
它只提供「取数」能力（行情 / K 线 / 财务 / 新闻 / 年报段落），不含任何「派发」——
派发是上一层的事（agents/dispatch.py 把 subagent 派发包成又一个 Provider）。

工具描述（description）是写给模型看的：模型完全靠它决定调哪个工具。
每个描述都写清「什么时候用 / 什么时候别用 / 返回什么形状」。

五个工具的分工：
  get_stock_quote    行情快照（现价、涨跌、量能）
  get_stock_kline    区间日线（走势、区间高低、区间涨跌）
  get_fundamentals   财务指标（营收/净利/毛利率/ROE/PE/PB/资产负债率）
  search_news        消息面（新闻、公告摘要）
  search_filings     年报正文段落（经营讨论、风险因素等）
"""

from __future__ import annotations

import time

from tools import data_source as ds

# ---------------------------------------------------------------- 工具实现


def _ok(content: str, latency: int, data=None) -> dict:
    return {"ok": True, "content": content, "error_type": None, "latency_ms": latency, "data": data}


def _err(content: str, error_type: str, latency: int) -> dict:
    return {"ok": False, "content": content, "error_type": error_type, "latency_ms": latency, "data": None}


def get_stock_quote(symbol: str) -> dict:
    t0 = time.perf_counter()
    sym = ds.resolve_symbol(symbol)
    if sym is None:
        return _err(f"认不出标的 {symbol!r}。可用：{ds.known_names()}。",
                    "empty", int((time.perf_counter() - t0) * 1000))
    m = ds.db()["market"][sym]
    q = m["quote"]
    pct = (q["price"] / q["prev_close"] - 1) * 100 if q.get("prev_close") else 0.0
    content = (
        f"【行情】{m['name']}({sym})\n"
        f"现价 {q['price']:.2f} 元/股（{pct:+.2f}%）\n"
        f"今开 {q['open']:.2f} / 昨收 {q['prev_close']:.2f} / 最高 {q['high']:.2f} / 最低 {q['low']:.2f}\n"
        f"成交 {q['volume_shares'] / 10000:.1f} 万股 · 成交额 {q['amount_yuan'] / 1e8:.2f} 亿元\n"
        f"数据时间：{q['as_of']}（示例数据）"
    )
    return _ok(content, int((time.perf_counter() - t0) * 1000), data={"symbol": sym, **q})


def get_stock_kline(symbol: str, start: str = "", end: str = "") -> dict:
    t0 = time.perf_counter()
    sym = ds.resolve_symbol(symbol)
    if sym is None:
        return _err(f"认不出标的 {symbol!r}。可用：{ds.known_names()}。",
                    "empty", int((time.perf_counter() - t0) * 1000))
    rows = ds.db()["market"][sym]["kline"]
    sel = [r for r in rows if (not start or r["date"] >= start) and (not end or r["date"] <= end)]
    if not sel:
        return _err(f"{ds.company_name(sym)} 在 {start or '起点'} ~ {end or '至今'} 没有数据点。",
                    "empty", int((time.perf_counter() - t0) * 1000))
    closes = [r["close"] for r in sel]
    chg = (closes[-1] / closes[0] - 1) * 100 if closes[0] else 0.0
    content = (
        f"【K线】{ds.company_name(sym)}({sym}) {sel[0]['date']} ~ {sel[-1]['date']}，共 {len(sel)} 个数据点\n"
        f"区间首收盘 {closes[0]:.2f} / 末收盘 {closes[-1]:.2f}（区间 {chg:+.2f}%）\n"
        f"区间最低 {min(closes):.2f} / 最高 {max(closes):.2f}\n"
        f"（示例数据 · 月度收盘点。要素：末值 {closes[-1]:.2f}）"
    )
    return _ok(content, int((time.perf_counter() - t0) * 1000),
               data={"symbol": sym, "rows": sel})


def get_fundamentals(symbol: str, year: str = "") -> dict:
    t0 = time.perf_counter()
    sym = ds.resolve_symbol(symbol)
    if sym is None:
        return _err(f"认不出标的 {symbol!r}。可用：{ds.known_names()}。",
                    "empty", int((time.perf_counter() - t0) * 1000))
    years = ds.db()["fundamentals"].get(sym, {})
    if year:
        if year not in years:
            return _err(f"{ds.company_name(sym)} 没有 {year} 年的财务数据。",
                        "empty", int((time.perf_counter() - t0) * 1000))
        years = {year: years[year]}
    lines = [f"【财务】{ds.company_name(sym)}({sym})"]
    for y, f in sorted(years.items()):
        lines.append(
            f"{y}：营收 {f['revenue_yi']:.1f} 亿 · 归母净利 {f['net_profit_yi']:.1f} 亿 · "
            f"毛利率 {f['gross_margin_pct']:.1f}% · ROE {f['roe_pct']:.1f}% · "
            f"PE {f['pe']:.1f} · PB {f['pb']:.1f} · 资产负债率 {f['debt_ratio_pct']:.1f}%"
        )
    lines.append("（示例数据）")
    return _ok("\n".join(lines), int((time.perf_counter() - t0) * 1000), data={"symbol": sym, "years": years})


def search_news(keyword: str, limit: int = 5) -> dict:
    t0 = time.perf_counter()
    key = (keyword or "").strip()
    if not key:
        return _err("keyword 不能为空。", "exec_error", int((time.perf_counter() - t0) * 1000))
    sym = ds.resolve_symbol(key)
    hits = []
    for n in ds.db()["news"]:
        match = (sym and n["company"] == sym) or (key in n["title"]) or (key in n["summary"]) \
            or (ds.resolve_symbol(n["company"]) and ds.company_name(n["company"]) in key)
        if match:
            hits.append(n)
    hits = hits[: max(1, int(limit or 5))]
    if not hits:
        return _err(f"没有与 {key!r} 相关的新闻。可用标的：{ds.known_names()}。",
                    "empty", int((time.perf_counter() - t0) * 1000))
    lines = [f"【新闻】命中 {len(hits)} 条（关键词：{key}）"]
    for n in hits:
        lines.append(f"- {n['date']} {ds.company_name(n['company'])}｜{n['title']}（{n['source']}）\n  {n['summary']}")
    lines.append("（示例数据）")
    return _ok("\n".join(lines), int((time.perf_counter() - t0) * 1000), data={"hits": hits})


def _shingles(text: str, k: int = 2) -> list[str]:
    clean = "".join(ch for ch in text if ch.strip())
    return [clean[i:i + k] for i in range(max(0, len(clean) - k + 1))] or [clean]


def search_filings(query: str, company: str = "") -> dict:
    t0 = time.perf_counter()
    q = (query or "").strip()
    if not q:
        return _err("query 不能为空。", "exec_error", int((time.perf_counter() - t0) * 1000))
    sym = ds.resolve_symbol(company) if company else None
    grams = _shingles(q)
    scored = []
    for f in ds.db()["filings"]:
        if sym and f["company"] != sym:
            continue
        text = f["text"]
        score = sum(text.count(g) for g in grams)
        if score > 0:
            scored.append((score, f))
    scored.sort(key=lambda x: -x[0])
    if not scored:
        scope = f"（限定 {ds.company_name(sym)}）" if sym else ""
        return _err(f"年报里没检索到与 {q!r} 相关的段落{scope}。",
                    "empty", int((time.perf_counter() - t0) * 1000))
    top = [f for _s, f in scored[:3]]
    lines = [f"【年报段落】命中 {len(top)} 段（query：{q}）"]
    for f in top:
        lines.append(f"- {ds.company_name(f['company'])} {f['year']}年报 第{f['page']}页 · {f['section']}\n  {f['text']}")
    lines.append("（示例数据 · 引用时请带上公司与页码）")
    return _ok("\n".join(lines), int((time.perf_counter() - t0) * 1000), data={"hits": top})


TOOL_IMPLS = {
    "get_stock_quote": get_stock_quote,
    "get_stock_kline": get_stock_kline,
    "get_fundamentals": get_fundamentals,
    "search_news": search_news,
    "search_filings": search_filings,
}

# ---------------------------------------------------------------- Schema 定义

TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "get_stock_quote",
            "description": (
                "查一只股票的**实时行情快照**：现价、涨跌幅、今开昨收、最高最低、成交量额。"
                "\n用于：回答「现在多少钱、今天涨跌多少」。"
                "\n不要用于：看一段时间走势 → 用 get_stock_kline；看财务 → 用 get_fundamentals。"
            ),
            "parameters": {
                "type": "object",
                "properties": {"symbol": {"type": "string", "description": "股票简称或 6 位代码，如 海康威视 / 002415。"}},
                "required": ["symbol"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_stock_kline",
            "description": (
                "查一只股票某个时间区间的**日线走势摘要**：区间首末收盘、区间涨跌、区间高低。"
                "\n用于：判断「最近一年是涨是跌、波动大不大」。"
                "\n不要用于：只看当前价格 → 用 get_stock_quote。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "股票简称或 6 位代码。"},
                    "start": {"type": "string", "description": "起始日期 YYYY-MM-DD，可省略。"},
                    "end": {"type": "string", "description": "结束日期 YYYY-MM-DD，可省略。"},
                },
                "required": ["symbol"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_fundamentals",
            "description": (
                "查一只股票的**财务指标**：营收、归母净利、毛利率、ROE、PE、PB、资产负债率。"
                "\n用于：判断基本面好坏、盈利质量与估值高低。"
                "\n不要用于：查原文表述 → 用 search_filings；查行情 → 用 get_stock_quote。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "股票简称或 6 位代码。"},
                    "year": {"type": "string", "description": "限定年份，如 2024；省略则返回全部年份。"},
                },
                "required": ["symbol"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_news",
            "description": (
                "按关键词搜**新闻与公告**摘要，返回日期 + 标题 + 一句话摘要。"
                "\n用于：判断消息面、有没有负面事件、最近有什么催化。"
                "\n不要用于：查年报正文段落 → 用 search_filings；查财务数字 → 用 get_fundamentals。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "keyword": {"type": "string", "description": "公司简称或事件关键词。"},
                    "limit": {"type": "integer", "description": "返回条数，默认 5。"},
                },
                "required": ["keyword"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_filings",
            "description": (
                "在**年报正文**里按问题检索最相关的段落（经营情况讨论、风险因素等），返回带公司与页码的原文。"
                "\n用于：找「公司自己怎么说」——风险因素、经营讨论、研发投入的原话。"
                "\n不要用于：查新闻 → 用 search_news；查结构化财务数字 → 用 get_fundamentals。"
                "\n引用时务必写出公司与页码。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索问句，如「主要风险有哪些」。"},
                    "company": {"type": "string", "description": "限定公司简称，可省略。"},
                },
                "required": ["query"],
            },
        },
    },
]


def tool_names() -> set[str]:
    return {t["function"]["name"] for t in TOOL_SPECS}


class ResearchToolProvider:
    """基础工具层：把上面五个取数工具接到离线数据源上。实现 ToolProvider 契约。

    只暴露「取数」，不暴露「派发」——派发由 agents/dispatch.py 在其之上叠加。
    """

    name = "research_tools"

    def openai_tools(self) -> list[dict]:
        return TOOL_SPECS

    async def call(self, tool_name: str, args: dict) -> dict:
        """执行一次工具调用。永远不返回异常：失败也变成结构化结果。"""
        impl = TOOL_IMPLS.get(tool_name)
        if impl is None:
            return {"ok": False, "content": f"没有名为 {tool_name} 的工具",
                    "error_type": "exec_error", "latency_ms": 0, "data": None}
        try:
            return impl(**(args or {}))
        except TypeError as e:
            return {"ok": False, "content": f"参数不匹配：{e}",
                    "error_type": "exec_error", "latency_ms": 0, "data": None}
        except Exception as e:                       # 兜底，保证循环不断
            return {"ok": False, "content": f"工具执行异常：{type(e).__name__}: {e}",
                    "error_type": "exec_error", "latency_ms": 0, "data": None}
