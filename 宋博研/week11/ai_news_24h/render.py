"""把采集结果渲染成 Markdown 日报。"""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

from .curate import CATEGORY_ORDER, pick_highlights


def _fmt(dt: datetime, tz: ZoneInfo, fmt: str = "%Y-%m-%d %H:%M") -> str:
    return dt.astimezone(tz).strftime(fmt)


def _utc_offset_label(dt: datetime, tz: ZoneInfo) -> str:
    off = dt.astimezone(tz).strftime("%z")
    if not off:
        return "UTC"
    return f"UTC{off[:3]}:{off[3:]}"


def _escape_title(title: str) -> str:
    return (title or "").replace("[", "\\[").replace("]", "\\]")


def _link_md(item: dict) -> str:
    return f"[{_escape_title(item.get('title', ''))}]({item.get('url', '')})"


def _source_line(item: dict, tz: ZoneInfo) -> str:
    when = _fmt(item["published"], tz, "%m-%d %H:%M") if item.get("published") else "时间未知"
    line = f"{item.get('source', '')} · {when}"
    also = item.get("also") or []
    if also:
        line += f" · 另见：{'、'.join(also)}"
    return line


def _item_block(item: dict, tz: ZoneInfo) -> str:
    lines = [f"- {_link_md(item)} — {_source_line(item, tz)}"]
    summary = (item.get("summary") or "").strip()
    if summary:
        lines.append(f"  {summary}")
    return "\n".join(lines)


def render_report(data: dict) -> str:
    """data = pipeline.collect() 的返回值；输出可直接落盘的 Markdown 文本。"""
    tz: ZoneInfo = data["tz"]
    tz_name: str = data["tz_name"]
    now: datetime = data["generated_at"]
    start: datetime = data["start"]
    end: datetime = data["end"]
    grouped = data["grouped"]
    stats = data["stats"]
    items = data["items"]
    failures = data["failed_sources"]
    total_sources = stats["sources_total"]
    ok_sources = stats["sources_ok"]

    lines = [
        f"# AI 圈 24 小时新闻日报 · {_fmt(now, tz, '%Y-%m-%d')}",
        "",
        f"> 时间窗：{_fmt(start, tz)} — {_fmt(end, tz)}（{tz_name}，{_utc_offset_label(end, tz)}）",
        f"> 采集：{ok_sources}/{total_sources} 个源成功 · 窗口内 {stats['in_window']} 条 → 去重后 {stats['unique']} 条",
        f"> 生成时间：{_fmt(now, tz)}（{tz_name}）",
        "",
    ]

    if not items:
        lines += [
            "## 结果",
            "",
            "时间窗内没有采集到新闻。请查看下方「未覆盖的源」和「采集自检」，"
            "必要时补源或用 `--window-hours` 放宽时间窗。",
            "",
        ]
    else:
        highlights = pick_highlights(items, 5)
        if highlights:
            lines += ["## 重点速览（按来源权重与时间取前 5 条）", ""]
            for i, item in enumerate(highlights, 1):
                lines.append(f"{i}. {_link_md(item)} — {_source_line(item, tz)}")
            lines.append("")

        for key, label in CATEGORY_ORDER:
            bucket = grouped.get(key) or []
            if not bucket:
                continue
            lines += [f"## {label}（{len(bucket)}）", ""]
            for item in bucket:
                lines.append(_item_block(item, tz))
                lines.append("")

    lines += ["## 未覆盖的源", ""]
    if failures:
        for f in failures:
            lines.append(f"- {f['name']}：{f['error']}")
    else:
        lines.append(f"无：{total_sources} 个源全部抓取成功。")

    lines += [
        "",
        "## 采集自检",
        "",
        f"- 抓取成功：{ok_sources}/{total_sources} 个源"
        + (f"；失败 {len(failures)} 个源" if failures else ""),
        f"- 窗口内条目：{stats['in_window']} 条；去重合并：{stats['merged']} 条；"
        f"每源限流剔除：{stats['limited']} 条；最终：{stats['unique']} 条",
        f"- 剔除：无发布时间 {stats['undated']} 条 · 早于时间窗 {stats['too_old']} 条 · "
        f"晚于生成时间 {stats['too_new']} 条 · 缺标题或链接 {stats['invalid']} 条",
        "- 时间比较均在 UTC 完成，展示时间已换算到日报时区",
        "",
        "---",
        "",
        "生成工具：ai_news_24h（自包含技能包，见 SKILL.md）",
        "",
    ]
    return "\n".join(lines).rstrip() + "\n"
