#!/usr/bin/env python3
"""检查简历 HTML 中的占位符，并按版块统计。

用法：
    python3 check_resume.py resume.html
    python3 check_resume.py resume.html --list
    python3 check_resume.py resume.html --strict
    python3 check_resume.py resume.html --json

只依赖 Python 标准库。占位符格式为 {{键名}}。
支持两种版块标记：`<section data-section="...">` 和 resume.html 的 `.section-title`。
退出码：
    0  正常完成（--strict 时表示已无占位符）
    1  --strict 且仍有占位符，或文件读取/解析失败
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

PLACEHOLDER_RE = re.compile(r"\{\{([^{}\r\n]+)\}\}")
SECTION_OPEN_RE = re.compile(r"<section\b[^>]*>", re.IGNORECASE)
SECTION_CLOSE_RE = re.compile(r"</section\s*>", re.IGNORECASE)
DATA_SECTION_RE = re.compile(r"""data-section\s*=\s*["']([^"']+)["']""", re.IGNORECASE)
TITLE_RE = re.compile(r"<title\b[^>]*>.*?</title\s*>", re.IGNORECASE | re.DOTALL)
HEADER_RE = re.compile(r"<header\b[^>]*>.*?</header\s*>", re.IGNORECASE | re.DOTALL)
HEADING_RE = re.compile(
    r"<(?P<tag>div|h[1-6])\b[^>]*class\s*=\s*[\"'][^\"']*section-title[^\"']*[\"'][^>]*>"
    r"(?P<title>.*?)</(?P=tag)\s*>",
    re.IGNORECASE | re.DOTALL,
)
HIDDEN_RE = re.compile(
    r"<!--.*?-->|<script\b[^>]*>.*?</script\s*>|<style\b[^>]*>.*?</style\s*>",
    re.IGNORECASE | re.DOTALL,
)

HEADING_TO_SECTION = {
    "专业技能": "skills",
    "教育背景": "education",
    "工作经历": "work",
    "项目经历": "projects",
    "自我评价": "summary",
    "证书与荣誉": "extras",
    "荣誉证书": "extras",
    "个人优势": "summary",
}

SECTION_LABELS = {
    "header": "基本信息",
    "skills": "专业技能",
    "work": "工作经历",
    "projects": "项目经历",
    "education": "教育背景",
    "extras": "证书与荣誉",
    "summary": "自我评价",
    "title": "网页标题",
    "outside": "未分区",
}


def find_section_intervals(text: str) -> list[tuple[int, int, str]]:
    """返回 (开始, 结束, data-section) 区间，支持嵌套 section。"""
    intervals: list[tuple[int, int, str]] = []
    stack: list[tuple[int, str | None]] = []

    events: list[tuple[int, str, re.Match[str]]] = []
    events.extend((m.start(), "open", m) for m in SECTION_OPEN_RE.finditer(text))
    events.extend((m.start(), "close", m) for m in SECTION_CLOSE_RE.finditer(text))
    events.sort(key=lambda item: item[0])

    for _, kind, match in events:
        if kind == "open":
            attr = DATA_SECTION_RE.search(match.group(0))
            stack.append((match.end(), attr.group(1) if attr else None))
        elif stack:
            start, name = stack.pop()
            if name:
                intervals.append((start, match.start(), name))

    return intervals


def find_hidden_intervals(text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in HIDDEN_RE.finditer(text)]


def find_title_intervals(text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in TITLE_RE.finditer(text)]


def find_header_intervals(text: str, hidden: list[tuple[int, int]]) -> list[tuple[int, int]]:
    return [
        (m.start(), m.end())
        for m in HEADER_RE.finditer(text)
        if not inside(m.start(), hidden)
    ]


def find_heading_intervals(
    text: str, hidden: list[tuple[int, int]]
) -> list[tuple[int, int, str]]:
    headings: list[tuple[int, int, str]] = []
    for match in HEADING_RE.finditer(text):
        if inside(match.start(), hidden):
            continue
        raw_title = re.sub(r"<[^>]+>", "", match.group("title"))
        title = " ".join(raw_title.split())
        headings.append((match.end(), match.start(), title))

    intervals: list[tuple[int, int, str]] = []
    for index, (start, _, title) in enumerate(headings):
        end = headings[index + 1][1] if index + 1 < len(headings) else len(text)
        name = HEADING_TO_SECTION.get(title, title or "outside")
        intervals.append((start, end, name))
    return intervals


def inside(pos: int, intervals: list[tuple[int, int]]) -> bool:
    return any(start <= pos < end for start, end in intervals)


def section_at(
    pos: int,
    intervals: list[tuple[int, int, str]],
    header_intervals: list[tuple[int, int]],
    heading_intervals: list[tuple[int, int, str]],
    title_intervals: list[tuple[int, int]],
) -> str:
    # 嵌套时取最内层（区间最短）的 section。
    matches = [(start, end, name) for start, end, name in intervals if start <= pos < end]
    if matches:
        return min(matches, key=lambda item: item[1] - item[0])[2]
    if inside(pos, header_intervals):
        return "header"
    matches = [(start, end, name) for start, end, name in heading_intervals if start <= pos < end]
    if matches:
        return min(matches, key=lambda item: item[1] - item[0])[2]
    if inside(pos, title_intervals):
        return "title"
    return "outside"


def analyze(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    hidden = find_hidden_intervals(text)
    intervals = find_section_intervals(text)
    header_intervals = find_header_intervals(text, hidden)
    heading_intervals = find_heading_intervals(text, hidden)
    title_intervals = find_title_intervals(text)

    occurrences: list[dict[str, Any]] = []
    for match in PLACEHOLDER_RE.finditer(text):
        if inside(match.start(), hidden):
            continue
        line = text.count("\n", 0, match.start()) + 1
        column = match.start() - (text.rfind("\n", 0, match.start()) + 1) + 1
        key = match.group(1).strip()
        occurrences.append(
            {
                "key": key,
                "section": section_at(
                    match.start(),
                    intervals,
                    header_intervals,
                    heading_intervals,
                    title_intervals,
                ),
                "line": line,
                "column": column,
            }
        )

    unique_keys = sorted({item["key"] for item in occurrences})
    sections: dict[str, int] = {}
    for item in occurrences:
        sections[item["section"]] = sections.get(item["section"], 0) + 1

    return {
        "file": str(path),
        "total": len(occurrences),
        "unique": len(unique_keys),
        "complete": len(occurrences) == 0,
        "sections": sections,
        "unique_keys": unique_keys,
        "occurrences": occurrences,
    }


def render_summary(result: dict[str, Any]) -> str:
    lines = [
        f"文件：{result['file']}",
        f"占位符：{result['total']} 处，{result['unique']} 类"
        + ("（已全部补全）" if result["complete"] else ""),
    ]
    if result["sections"]:
        lines.append("按版块：")
        for section, count in sorted(
            result["sections"].items(), key=lambda item: (-item[1], item[0])
        ):
            label = SECTION_LABELS.get(section, section)
            lines.append(f"  - {label}（{section}）：{count} 处")
    return "\n".join(lines)


def render_list(result: dict[str, Any]) -> str:
    lines = []
    for item in result["occurrences"]:
        label = SECTION_LABELS.get(item["section"], item["section"])
        lines.append(
            f"  行 {item['line']:>4}: " + "{{" + item["key"] + "}}" + f"  [{label}]"
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="检查简历 HTML 中的占位符")
    parser.add_argument("html", type=Path, help="简历 HTML 文件路径")
    parser.add_argument("--list", action="store_true", help="逐条列出占位符")
    parser.add_argument("--json", action="store_true", help="以 JSON 输出")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="仍有占位符时以退出码 1 结束",
    )
    args = parser.parse_args()

    try:
        result = analyze(args.html)
    except FileNotFoundError:
        print(f"错误：找不到文件 {args.html}", file=sys.stderr)
        return 1
    except UnicodeDecodeError as exc:
        print(f"错误：文件不是有效的 UTF-8 文本：{exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(render_summary(result))
        if args.list:
            print("占位符明细：")
            print(render_list(result))

    if args.strict and not result["complete"]:
        if not args.json:
            print("\n仍有占位符，未通过严格检查。", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
