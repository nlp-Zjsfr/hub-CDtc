"""
subagent 注册表：把 .trae/agents/*.md 读成「可派发的分析师」。

与 week11 的技能注册表是同一套「索引 + 按需取正文」的思路，但对象不同：
week11 管的是**方法**（面试流程），本周管的是**人**（一个个分析师）。

两层：
  索引层  name + description + when_to_use —— 常驻主 agent 的 system，
          让主 agent 知道「团队里有谁、各管什么」，才好决定把活派给谁；
  正文层  每个 .md 的正文就是该 subagent 的 system prompt（角色、口径、输出格式），
          只在真正派发它时加载，成为那个 subagent 独立上下文里的 system。

一句 .md 的 frontmatter 里还会写死这个 subagent **能用哪些工具**（tools）与
**最多走几步**（max_steps）——这是「最小权限」：行情分析师碰不到财务工具，
也就不会越界给出它不该给的基本面结论。
"""

from __future__ import annotations

import os
import re
from pathlib import Path

_DEFAULT = Path(__file__).resolve().parents[1] / ".trae" / "agents"

_FRONT = re.compile(r"^---\r?\n(.*?)\r?\n---\r?\n?(.*)$", re.S)


def agents_dir() -> Path:
    return Path(os.getenv("AGENTS_DIR") or _DEFAULT)


def _parse(text: str) -> tuple[dict, str]:
    """解析 .md 的 frontmatter 与正文。格式不对就返回空 dict，不抛异常。"""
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


def _split_tools(raw: str) -> list[str]:
    return [t.strip() for t in (raw or "").replace("、", ",").split(",") if t.strip()]


def list_agents() -> list[dict]:
    """扫描目录：每个 .md 一个 subagent，缺 frontmatter 也允许（name 退回文件名）。"""
    out: list[dict] = []
    root = agents_dir()
    if not root.exists():
        return out
    for f in sorted(root.glob("*.md")):
        meta, body = _parse(f.read_text(encoding="utf-8"))
        out.append({
            "name": meta.get("name") or f.stem,
            "description": meta.get("description", ""),
            "when_to_use": meta.get("when_to_use", ""),
            "tools": _split_tools(meta.get("tools", "")),
            "max_steps": int(meta.get("max_steps", "4") or 4),
            "body": body.strip(),
            "path": f,
        })
    return out


def index_block() -> str:
    """常驻主 agent system 的索引：一行一个 subagent。每轮都要付，所以要短。"""
    items = list_agents()
    if not items:
        return ""
    lines = ["【可派发的 subagent】用 dispatch_subagent 把活派给合适的分析师；"
             "每个分析师拿到你写的 brief 后独立查数，只把结论回给你："]
    for a in items:
        hint = a["when_to_use"] or a["description"]
        tools = "、".join(a["tools"]) or "（无）"
        lines.append(f"- {a['name']}：{a['description']}｜何时派：{hint}｜可用工具：{tools}")
    return "\n".join(lines)


def load(name: str) -> dict | None:
    """按名字取一个 subagent 定义；找不到返回 None（调用方据此报「没有这个分析师」）。"""
    for a in list_agents():
        if a["name"] == name:
            return a
    return None


def available_names() -> str:
    return "、".join(a["name"] for a in list_agents()) or "（目录为空）"
