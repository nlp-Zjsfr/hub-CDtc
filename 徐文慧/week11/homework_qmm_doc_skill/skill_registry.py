"""
技能注册表：索引常驻，正文按需。

和本讲课程代码同一套机制：
  - when_to_use 写给模型看
  - triggers 给规则匹配用
  - 命中后才把 SKILL.md 正文拼进 system
"""

from __future__ import annotations

import re
from pathlib import Path

SKILLS_DIR = Path(__file__).resolve().parent / "skills"
_FRONT = re.compile(r"^---\n(.*?)\n---\n?(.*)$", re.S)


def _parse(text: str) -> tuple[dict, str]:
    m = _FRONT.match(text)
    if not m:
        return {}, text
    meta: dict[str, str] = {}
    for line in m.group(1).splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        meta[k.strip()] = v.strip()
    return meta, m.group(2)


def list_skills() -> list[dict]:
    out: list[dict] = []
    if not SKILLS_DIR.exists():
        return out
    for p in sorted(SKILLS_DIR.iterdir()):
        f = p / "SKILL.md"
        if not p.is_dir() or not f.exists():
            continue
        meta, body = _parse(f.read_text(encoding="utf-8"))
        out.append({
            "name": meta.get("name") or p.name,
            "description": meta.get("description", ""),
            "when_to_use": meta.get("when_to_use", ""),
            "triggers": meta.get("triggers", ""),
            "version": meta.get("version", "1"),
            "body": body,
            "path": f,
        })
    return out


def index_block() -> str:
    items = list_skills()
    if not items:
        return ""
    lines = ["【可用技能】（需要时我会把它展开成完整流程）"]
    for s in items:
        lines.append(f"- {s['name']}：{s['description']}｜何时用：{s['when_to_use']}")
    return "\n".join(lines)


def triggers_of(skill: dict) -> list[str]:
    raw = (skill.get("triggers") or "").strip()
    if raw:
        return [t for t in re.split(r"[,，、\s]+", raw) if t]
    return [t for t in re.split(r"\s+", skill.get("when_to_use", "")) if len(t) >= 2]


def match(question: str, threshold: int = 1) -> list[str]:
    hits: list[tuple[str, int]] = []
    q = question or ""
    for s in list_skills():
        score = sum(1 for t in triggers_of(s) if t.lower() in q.lower())
        if score >= threshold:
            hits.append((s["name"], score))
    hits.sort(key=lambda x: x[1], reverse=True)
    return [n for n, _ in hits]


def load(name: str) -> str:
    for s in list_skills():
        if s["name"] == name:
            return s["body"].strip()
    return ""
