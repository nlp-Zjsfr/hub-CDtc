"""
主 Agent 节点：规划派发（planner）→ 动态派生多国 Subagent（Send 并行）→ 汇总对比（aggregator）→ 规则审查（reviewer）。

设计延续 week12 开源 Harness 对比课的四个核心原则：
  1. 派生子代理隔离：planner 只向每个 country_subagent 发送本国私有 SubagentState，互不影响；
  2. 只回结论不撑爆上下文：aggregator 只读各国 Subagent 回传的结构化报告与出处，不接触原始 RSS XML；
  3. 确定性规则审查：reviewer 用确定性规则检查国家覆盖、四维覆盖、出处标注、横向对比结构；
  4. 退回上限防死循环：审查不通过退回 aggregator 重写，最多退回 MAX_LOOPS=2 次。
"""

from __future__ import annotations

import json

from langgraph.types import Send

from common import llm_client
from common.countries import (
    ALL_COUNTRY_NAMES,
    COUNTRY_BY_NAME,
    DIMENSION_BY_KEY,
    FOCUS_DIMENSIONS,
    detect_countries,
    detect_focus_keys,
    match_country,
)
from multi_agent.state import MainState
from multi_agent.subagent import source_label

MAX_LOOPS = 2

# 一些不在 12 国名单内的常见国家，用于在离线/真模型规划阶段精准识别超范围请求
_OUT_OF_SCOPE_COUNTRIES = (
    "德国", "韩国", "巴西", "加拿大", "澳大利亚", "新加坡", "以色列",
    "沙特", "意大利", "西班牙", "荷兰", "瑞士", "瑞典", "墨西哥", "南非", "越南", "埃及",
)

PLAN_SYSTEM_PROMPT = """你是「多国 AI 新闻调研小组」的主 Agent 规划器。
本系统支持的 12 个目标国家名单：{all_countries}
支持的 4 个核心调研维度：{all_dimensions}

请根据用户问题：
1. 识别本次要调研的国家（如果用户没点名具体国家、或说「各国/12国/全部国家」，就返回全部 12 个国家）；
2. 识别需要重点关注的维度键名（从 ["ai_safety", "ai_defense", "ai_employment", "ai_infrastructure"] 中选择；未单独限定时返回全部 4 个）；
3. 为派生给各国的独立 Subagent 写一句简明通用的调研聚焦指令（task_brief），以及列出用户提到但不在 12 国名单里的国家（unsupported_countries）。

只输出合法 JSON，不要多余解释：
{{
  "countries": ["中国", "..."],
  "focus_keys": ["ai_safety", "ai_defense", "ai_employment", "ai_infrastructure"],
  "task_brief": "给每个国家 Subagent 的统一调研要求（一句话）",
  "unsupported_countries": []
}}"""

AGGREGATOR_SYSTEM_PROMPT = """你是「多国 AI 新闻调研小组」的主 Agent（汇总与跨国对比专家）。
你收到了各个独立派生国家 Subagent 回传的结构化调研结论与媒体出处。
请从各国本地媒体报道中提炼核心摘要，并逐维度用中文比较各国异同：{focus_labels}。
只能使用回传的事实，不把报道数量当作发展水平。每条结论必须列出支持它的所有新闻编号，
例如「来源：JP2 · …」的编号是 JP2。各国事实只能引用本国对应维度的编号。资料不足时留空数组。
只输出 JSON 对象，键为 summary 及本次各维度键，值为数组，每项格式为
{{"text":"中文比较结论","ids":["编号1","编号2"]}}。不要自行写出处、链接或表格，程序会据编号生成。"""


def _parse_json(text: str | None) -> dict | None:
    if not text:
        return None
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def _detect_scope_deterministic(question: str, requested_countries: list[str] | None) -> dict:
    """确定性范围识别：先认显式勾选的国家，再认问题里的国家，都没提默认全部 12 国。"""
    unsupported: list[str] = []
    explicit: list[str] = []
    for raw in requested_countries or []:
        hit = match_country(raw)
        if hit and hit not in explicit:
            explicit.append(hit)
        elif raw.strip():
            unsupported.append(f"{raw.strip()}（不在本次 12 国名单内）")

    mentioned = detect_countries(question)
    for other in _OUT_OF_SCOPE_COUNTRIES:
        if other in question:
            unsupported.append(f"{other}（不在本次 12 国名单内）")

    countries = explicit or mentioned or list(ALL_COUNTRY_NAMES)
    # 保持 12 国固定顺序
    countries = [c for c in ALL_COUNTRY_NAMES if c in countries]
    focus_keys = detect_focus_keys(question)

    # 仅当用户点名了不在名单里的国家、且没命中任何支持国家时，才作为不支持拒答；
    # 若同时提了支持国家，则对支持国家继续调研并记录 unsupported 提示。
    blocking_unsupported = unsupported if (unsupported and not explicit and not mentioned) else []

    return {
        "countries": countries,
        "focus_keys": focus_keys,
        "focus_labels": [DIMENSION_BY_KEY[k].label for k in focus_keys],
        "unsupported": list(dict.fromkeys(blocking_unsupported)),
        "warnings": list(dict.fromkeys(unsupported if not blocking_unsupported else [])),
    }


def planner(state: MainState) -> dict:
    """
    主 Agent 规划节点：解析范围、调用 DeepSeek（默认）细化调研指令，并生成各国家 Subagent 的派发清单。
    """
    question = state["question"].strip()
    live = bool(state.get("live", True))
    requested = state.get("requested_countries") or []
    scope = _detect_scope_deterministic(question, requested)
    token_records: list[dict] = []

    task_brief = (
        f"围绕「{'、'.join(scope['focus_labels'])}」检索本国最新 AI 公开新闻，"
        "提炼事实结论并严格标注媒体与日期出处，信息缺失时如实留空不编造。"
    )

    if live and not scope["unsupported"]:
        msg, usage = llm_client.chat(
            [
                {
                    "role": "system",
                    "content": PLAN_SYSTEM_PROMPT.format(
                        all_countries="、".join(ALL_COUNTRY_NAMES),
                        all_dimensions="、".join(f"{d.label}({d.key})" for d in FOCUS_DIMENSIONS),
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"用户问题：{question}\n"
                        + (f"用户已勾选国家：{'、'.join(requested)}\n" if requested else "")
                    ),
                },
            ],
            temperature=0.0,
            timeout=45.0,
        )
        token_records.append({
            "agent": "main:planner",
            "country": "主Agent",
            "model": usage["model"],
            "prompt": usage["prompt"],
            "completion": usage["completion"],
        })
        data = _parse_json(msg.content)
        if data:
            if not requested and isinstance(data.get("countries"), list):
                picked = []
                for raw in data["countries"]:
                    hit = match_country(str(raw))
                    if hit and hit not in picked:
                        picked.append(hit)
                if picked:
                    scope["countries"] = [c for c in ALL_COUNTRY_NAMES if c in picked]
            if isinstance(data.get("focus_keys"), list):
                valid_keys = [k for k in data["focus_keys"] if k in DIMENSION_BY_KEY]
                if valid_keys:
                    scope["focus_keys"] = [d.key for d in FOCUS_DIMENSIONS if d.key in valid_keys]
                    scope["focus_labels"] = [DIMENSION_BY_KEY[k].label for k in scope["focus_keys"]]
            if isinstance(data.get("task_brief"), str) and data["task_brief"].strip():
                task_brief = data["task_brief"].strip()[:240]
            if isinstance(data.get("unsupported_countries"), list):
                extra_unsup = [
                    f"{str(c).strip()}（不在本次 12 国名单内）"
                    for c in data["unsupported_countries"]
                    if str(c).strip() and not match_country(str(c))
                ]
                if extra_unsup and not detect_countries(question) and not requested:
                    scope["unsupported"] = list(dict.fromkeys(scope["unsupported"] + extra_unsup))

    if scope["unsupported"]:
        return {
            "scope": scope,
            "subagent_tasks": [],
            "token_usage": token_records,
            "log": [f"主Agent规划：超出支持国家范围（{'、'.join(scope['unsupported'])}），不派生 Subagent"],
        }

    tasks = [
        {
            "country": c,
            "code": COUNTRY_BY_NAME[c].code,
            "region": COUNTRY_BY_NAME[c].region,
            "focus_keys": scope["focus_keys"],
            "task_brief": task_brief,
        }
        for c in scope["countries"]
    ]
    mode_tag = "DeepSeek 规划" if live else "离线规则规划"
    return {
        "scope": scope,
        "subagent_tasks": tasks,
        "token_usage": token_records,
        "log": [
            f"主Agent规划（{mode_tag}）：派发 {len(tasks)} 个独立国家 Subagent"
            f"（{'、'.join(scope['countries'])}），聚焦 {'、'.join(scope['focus_labels'])}"
        ],
    }


def dispatch_subagents(state: MainState):
    """
    条件边：使用 LangGraph Send API 动态并行派生 N 个完全隔离的 country_subagent。
    若范围不支持（无任务），则短路直达 aggregator 输出拒答说明。
    """
    tasks = state.get("subagent_tasks") or []
    if not tasks:
        return "aggregator"
    live = bool(state.get("live", True))
    top_k = int(state.get("top_k") or 4)
    return [
        Send(
            "country_subagent",
            {
                "country": t["country"],
                "focus_keys": t["focus_keys"],
                "question": state["question"],
                "task_brief": t["task_brief"],
                "live": live,
                "top_k": top_k,
            },
        )
        for t in tasks
    ]


def _ordered_reports(state: MainState) -> list[dict]:
    """按 12 国标准顺序排列，确保并行完成顺序不影响最终汇总排版。"""
    order = {name: i for i, name in enumerate(ALL_COUNTRY_NAMES)}
    # 若存在重复（理论上不会），按国家去重保留最新
    by_country: dict[str, dict] = {}
    for rep in state.get("subagent_reports") or []:
        by_country[rep["country"]] = rep
    return sorted(by_country.values(), key=lambda r: order.get(r["country"], 999))


def _refusal_reason(state: MainState, reports: list[dict]) -> str:
    scope = state["scope"]
    if scope.get("unsupported"):
        return (
            f"本系统当前支持调研的 12 个国家为：{'、'.join(ALL_COUNTRY_NAMES)}，"
            f"暂不支持：{'、'.join(scope['unsupported'])}。"
        )
    usable = [r for r in reports if r.get("status") == "ok" and r.get("news_count", 0) > 0]
    if not usable:
        return "未取得符合本国媒体和当地语言要求的可引用 AI 报道，无法生成对比报告。"
    return ""


def _render_report(state: MainState, reports: list[dict], analysis: dict | None = None) -> str:
    """两个模式共用经过筛选的国家表、报道和缺口。模型只补充有出处的比较结论。"""
    scope = state["scope"]
    focus_keys = scope["focus_keys"]
    ok_reports = [r for r in reports if r.get("status") == "ok"]
    err_reports = [r for r in reports if r.get("status") != "ok"]

    sources = {c["id"]: c for r in reports for c in r["citations"]}

    def comparisons(key: str) -> list[str]:
        rows = (analysis or {}).get(key)
        result = []
        if not isinstance(rows, list):
            return result
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get("text"), str):
                continue
            text = " ".join(row["text"].split())
            ids = row.get("ids")
            if not text or "来源" in text or "://" in text or not isinstance(ids, list) or not ids:
                continue
            if not all(isinstance(i, str) and i in sources for i in ids):
                continue
            if key != "summary" and any(sources[i]["dimension"] != key for i in ids):
                continue
            attributed = {sources[i]["source_country"] for i in ids}
            # 先识别长国名，避免把“印度尼西亚”的引用也算给“印度”。
            mentioned = text
            for report in sorted(reports, key=lambda r: len(r["country"]), reverse=True):
                name = report["country"]
                if name in mentioned and COUNTRY_BY_NAME[name].code not in attributed:
                    break
                mentioned = mentioned.replace(name, "")
            else:
                labels = "；".join(f"{i} · {source_label(sources[i])}" for i in dict.fromkeys(ids))
                result.append(f"- {text}（来源：{labels}）")
        return result

    mode = "本国媒体 · 当地语言" if state["live"] else "本国媒体 · 当地语言 · 离线模式"
    lines: list[str] = [
        f"# 全球 {len(reports)} 国 AI 动态汇总与横向对比报告（{mode}）",
        "",
        "## 一、核心执行摘要",
    ]
    first_bullet = (
        f"- 本次主 Agent 并行派生 {len(reports)} 个互不干扰的独立国家 Subagent，"
        f"成功回收 {len(ok_reports)} 个国家的公开 AI 新闻报告，重点覆盖 {'、'.join(scope['focus_labels'])}。"
    )
    if not state["live"] and state["loop_count"] == 0:
        # 故意漏掉「来源」，触发 reviewer 退回重写
        lines.append(first_bullet)
    else:
        lines.append(first_bullet + "（来源：各国 Subagent 实时新闻汇总）")

    sections = {key: comparisons(key) for key in ["summary", *focus_keys]}
    if state["live"] and not any(sections.values()):
        lines.append("主 Agent 未返回带有效本地来源编号的分析，以下仅列各国核对后的报道。")
    lines.extend(sections["summary"])

    lines.extend([
        "",
        "## 二、各国四维核心动态对比总表",
        "",
        "| 国家 | 区域 | AI安全 | AI国防应用 | AI民生就业 | AI建设 |",
        "|---|---|---|---|---|---|",
    ])
    for r in reports:
        cells = []
        for k in ("ai_safety", "ai_defense", "ai_employment", "ai_infrastructure"):
            d = (r.get("dimensions") or {}).get(k)
            if not d:
                cells.append("未纳入本次范围")
            elif d.get("status") == "ok":
                cells.append(d.get("headline", "已命中").replace("|", "／")[:38])
            else:
                cells.append("未命中/异常")
        lines.append(f"| {r['country']} | {r['region']} | {' | '.join(cells)} |")

    lines.extend(["", "## 三、分维度横向对比"])
    for k in focus_keys:
        dim = DIMENSION_BY_KEY[k]
        lines.append(f"\n### {dim.label}")
        lines.extend(sections[k])
        hits = 0
        for r in ok_reports:
            d = (r.get("dimensions") or {}).get(k)
            if d and d.get("status") == "ok" and d.get("findings"):
                lines.append(f"- **{r['country']}**：{d['findings'][0]}")
                hits += 1
        if hits == 0:
            lines.append(f"- 本次检索在{dim.label}维度未命中公开新闻。（来源：各国 Subagent 实时新闻检索）")

    lines.extend(["", "## 四、检索缺口与故障隔离说明"])
    gaps_any = False
    for r in err_reports:
        lines.append(
            f"- {r['country']} Subagent 状态为 {r['status']}（{r.get('error') or '未命中公开报道'}），"
            "因严格隔离未影响其余国家汇总。（来源：主 Agent 故障隔离日志）"
        )
        gaps_any = True
    for r in ok_reports:
        if r.get("gaps"):
            lines.append(
                f"- {r['country']} 存在部分维度缺口：{'；'.join(r['gaps'])}。（来源：{r['country']} Subagent 回传）"
            )
            gaps_any = True
    if not gaps_any:
        lines.append("- 本次全部目标国家与核心维度均有公开新闻命中，无重大缺口。（来源：主 Agent 完整性核查）")

    return "\n".join(lines)


def _live_aggregate_draft(state: MainState, reports: list[dict]) -> tuple[str, dict]:
    """默认模式：主 Agent 调用 DeepSeek API 汇总并深度横向对比各国 Subagent 报告。"""
    scope = state["scope"]
    focus_labels = "、".join(scope["focus_labels"])

    blocks: list[str] = []
    for r in reports:
        dim_lines = []
        for k in scope["focus_keys"]:
            d = (r.get("dimensions") or {}).get(k, {})
            label = DIMENSION_BY_KEY[k].label
            findings = d.get("findings") or ["（无命中）"]
            dim_lines.append(f"  - {label} ({k}) [{d.get('status', 'gap')}]：{' ； '.join(findings)}")
        gap_line = f"  - 缺口：{'；'.join(r['gaps'])}" if r.get("gaps") else ""
        blocks.append(
            f"### {r['country']}（{r['region']}，状态={r['status']}，新闻数={r['news_count']}）\n"
            f"- 概览：{r['summary']}\n"
            + "\n".join(dim_lines)
            + ("\n" + gap_line if gap_line else "")
        )

    issues = (state.get("review") or {}).get("issues") or []
    fix_block = (
        "\n\n【重要：上一稿未通过规则审查，请逐条修正以下问题】\n"
        + "\n".join(f"- {i}" for i in issues)
        if issues
        else ""
    )

    user_content = (
        f"用户调研问题：{state['question']}\n"
        f"目标国家（共 {len(reports)} 国）：{'、'.join(r['country'] for r in reports)}\n"
        f"核心关注维度：{focus_labels}\n\n"
        "以下是各个独立派生国家 Subagent 回传的结构化结论与媒体出处：\n\n"
        + "\n\n".join(blocks)
        + fix_block
    )

    msg, usage = llm_client.chat(
        [
            {
                "role": "system",
                "content": AGGREGATOR_SYSTEM_PROMPT.format(focus_labels=focus_labels),
            },
            {"role": "user", "content": user_content},
        ],
        temperature=0.0,
        timeout=120.0,
    )
    analysis = _parse_json(msg.content)
    draft = _render_report(state, reports, analysis)
    return draft, usage


def aggregator(state: MainState) -> dict:
    """主 Agent 汇总与横向对比节点：等待所有派生 Subagent 完成后执行。"""
    reports = _ordered_reports(state)
    reason = _refusal_reason(state, reports)
    if reason:
        return {
            "draft": f"无法回答：{reason}",
            "log": ["主Agent汇总：不满足调研范围或无有效新闻，按规则拒答"],
        }

    live = bool(state.get("live", True))
    token_records: list[dict] = []
    if live:
        draft, usage = _live_aggregate_draft(state, reports)
        token_records.append({
            "agent": f"main:aggregator(v{state['loop_count'] + 1})",
            "country": "主Agent",
            "model": usage["model"],
            "prompt": usage["prompt"],
            "completion": usage["completion"],
        })
        mode_tag = "DeepSeek 汇总对比"
    else:
        draft = _render_report(state, reports)
        mode_tag = "离线规则汇总"

    return {
        "draft": draft,
        "token_usage": token_records,
        "log": [
            f"主Agent汇总（{mode_tag}）：整合 {len(reports)} 个国家 Subagent 报告，完成第 {state['loop_count'] + 1} 稿"
        ],
    }


def reviewer(state: MainState) -> dict:
    """
    确定性规则审查节点（不依赖模型自觉）：
      1. 国家覆盖核对：所有成功产出报告的国家都必须出现在报告中；
      2. 维度覆盖核对：本次请求的全部核心维度都必须在报告中被讨论；
      3. 出处核对：每一条以「- 」开头的结论都必须包含「来源」；
      4. 横向对比核对：涉及 >=2 个国家时，必须包含跨国对比表格或对比章节。
    """
    draft = state.get("draft") or ""
    refusal = draft.strip().startswith("无法回答")
    issues: list[str] = []

    if not refusal:
        reports = _ordered_reports(state)
        if "主 Agent 未返回带有效本地来源编号的分析" in draft:
            issues.append("请按指定 JSON 格式输出分析，每项 ids 均需引用对应国家和维度的现有新闻编号")
        ok_countries = [r["country"] for r in reports if r.get("status") == "ok" and r.get("news_count", 0) > 0]
        for c in ok_countries:
            if c not in draft:
                issues.append(f"报告遗漏了已回传结果的国家：{c}")

        dim_check_tokens = {
            "ai_safety": ("安全", "治理", "监管"),
            "ai_defense": ("国防", "军事"),
            "ai_employment": ("就业", "民生", "岗位", "劳动力"),
            "ai_infrastructure": ("建设", "算力", "基础设施", "数据中心", "基建"),
        }
        for k in state["scope"].get("focus_keys", []):
            tokens = dim_check_tokens.get(k, (DIMENSION_BY_KEY[k].label,))
            if not any(t in draft for t in tokens):
                issues.append(f"报告未覆盖核心关注维度：{DIMENSION_BY_KEY[k].label}")

        for line in draft.splitlines():
            s = line.strip()
            if s.startswith("- ") and "来源" not in s:
                issues.append(f"该条结论缺少出处标注：{s[:28]}…")

        if len(ok_countries) >= 2:
            table_rows = [l for l in draft.splitlines() if l.strip().startswith("|") and l.strip().endswith("|")]
            if len(table_rows) < 3 and "对比" not in draft:
                issues.append("多国报告缺少横向对比表格或跨国对比章节")

    passed = not issues
    loop_count = state["loop_count"] + (0 if passed else 1)
    verdict = "通过" if passed else f"退回（{len(issues)} 条问题）"
    return {
        "review": {"passed": passed, "issues": issues[:8]},
        "loop_count": loop_count,
        "log": [f"主Agent审查：{verdict}"],
    }


def route_after_review(state: MainState) -> str:
    """条件边：通过或退回次数达上限（MAX_LOOPS=2）则结束，否则退回主 Agent 重写。"""
    if state["review"].get("passed") or state["loop_count"] >= MAX_LOOPS:
        return "end"
    return "aggregator"
