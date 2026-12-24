#!/usr/bin/env python3
"""用 JSON 答案批量填充简历 HTML 中的 {{占位符}}。

用法：
    python3 fill_resume.py resume.html answers.json
    python3 fill_resume.py resume.html answers.json --in-place
    python3 fill_resume.py resume.html answers.json --out resume-v2.html
    python3 fill_resume.py resume.html answers.json --in-place --strict
    python3 fill_resume.py resume.html answers.json --dry-run

answers.json 的格式：
    {"姓名": "张三", "工作1-公司名称": "某公司"}

说明：
- 只替换 `{{键名}}`，答案值会做 HTML 转义，适合普通文本。
- 默认不覆盖原文件，输出到 `<原文件名>-filled.html`。
- `--strict` 在填充后仍有占位符时返回退出码 1。
- 只依赖 Python 标准库。
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
from pathlib import Path
from typing import Any

PLACEHOLDER_RE = re.compile(r"\{\{([^{}\r\n]+)\}\}")
HIDDEN_RE = re.compile(
    r"<!--.*?-->|<script\b[^>]*>.*?</script\s*>|<style\b[^>]*>.*?</style\s*>",
    re.IGNORECASE | re.DOTALL,
)


def hidden_intervals(text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in HIDDEN_RE.finditer(text)]


def is_hidden(pos: int, intervals: list[tuple[int, int]]) -> bool:
    return any(start <= pos < end for start, end in intervals)


def load_answers(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"找不到答案文件：{path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"答案文件不是有效 JSON：{exc}") from exc

    if not isinstance(data, dict):
        raise ValueError("答案 JSON 的顶层必须是对象，例如 {\"姓名\": \"张三\"}")

    answers: dict[str, Any] = {}
    for raw_key, value in data.items():
        if not isinstance(raw_key, str) or not raw_key.strip():
            raise ValueError(f"答案中存在无效键：{raw_key!r}")
        if not isinstance(value, (str, int, float, bool)) and value is not None:
            raise ValueError(
                f"键 {raw_key!r} 的值必须是字符串、数字或布尔值；"
                "列表请用分号连接为一个字符串。"
            )
        answers[raw_key.strip()] = value
    return answers


def fill(text: str, answers: dict[str, Any]) -> tuple[str, list[str], int, set[str]]:
    hidden = hidden_intervals(text)
    pieces: list[str] = []
    cursor = 0
    replaced = 0
    unresolved: list[str] = []
    used_keys: set[str] = set()

    for match in PLACEHOLDER_RE.finditer(text):
        pieces.append(text[cursor : match.start()])
        raw = match.group(0)
        key = match.group(1).strip()

        if is_hidden(match.start(), hidden):
            pieces.append(raw)
            cursor = match.end()
            continue

        if key in answers:
            used_keys.add(key)
        value = answers.get(key)
        if value is None or (isinstance(value, str) and value.strip() == ""):
            pieces.append(raw)
            unresolved.append(key)
        else:
            pieces.append(html.escape(str(value), quote=False))
            replaced += 1
        cursor = match.end()

    pieces.append(text[cursor:])
    return "".join(pieces), unresolved, replaced, used_keys


def main() -> int:
    parser = argparse.ArgumentParser(description="用 JSON 答案填充简历 HTML 占位符")
    parser.add_argument("html", type=Path, help="简历 HTML 文件路径")
    parser.add_argument("answers", type=Path, help="答案 JSON 文件路径")
    output_group = parser.add_mutually_exclusive_group()
    output_group.add_argument(
        "--out",
        type=Path,
        help="输出文件路径（与 --in-place 二选一）",
    )
    output_group.add_argument(
        "--in-place",
        action="store_true",
        help="直接覆盖输入 HTML（建议先备份）",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="填充后仍有占位符时以退出码 1 结束",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只检查将要发生的变化，不写文件",
    )
    parser.add_argument("--json", action="store_true", help="以 JSON 输出结果")
    args = parser.parse_args()

    try:
        original = args.html.read_text(encoding="utf-8")
        answers = load_answers(args.answers)
    except FileNotFoundError:
        print(f"错误：找不到文件 {args.html}", file=sys.stderr)
        return 1
    except UnicodeDecodeError as exc:
        print(f"错误：HTML 不是有效的 UTF-8 文本：{exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1

    filled, unresolved, replaced, used_keys = fill(original, answers)
    unknown_keys = sorted(set(answers) - used_keys)

    if args.in_place:
        target = args.html
    elif args.out:
        target = args.out
    else:
        target = args.html.with_name(args.html.stem + "-filled.html")

    result = {
        "file": str(args.html),
        "output": None if args.dry_run else str(target),
        "replaced": replaced,
        "unresolved_count": len(unresolved),
        "unresolved_keys": sorted(set(unresolved)),
        "unknown_keys": unknown_keys,
        "dry_run": args.dry_run,
    }

    if not args.dry_run:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(filled, encoding="utf-8")

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"已替换：{replaced} 处")
        print(f"仍待补全：{len(unresolved)} 处，{len(set(unresolved))} 类")
        if args.dry_run:
            print("（dry-run，未写入文件）")
        elif args.in_place:
            print(f"已写回：{args.html}")
        else:
            print(f"已输出：{result['output']}")

        if unresolved:
            print("待补全键：")
            for key in sorted(set(unresolved)):
                print(f"  - {key}")
        if unknown_keys:
            print("答案中存在未在 HTML 里匹配到的键（请检查拼写）：")
            for key in unknown_keys:
                print(f"  - {key}")

    if args.strict and unresolved:
        if not args.json:
            print("\n仍有占位符，未通过严格检查。", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
