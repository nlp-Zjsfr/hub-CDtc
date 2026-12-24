"""
技能注册表：渐进式披露的落点（改自 week11-记忆与技能/code/skills/registry.py）。

三层是这一讲的核心机制，在本作业里这样对应：
  索引层  name + when_to_use  —— 常驻 system，每个几十 tokens，每轮都付
  正文层  步骤 / 口径 / 输出格式 / 自检 —— 命中后才加载（本作业由模型调 load_skill 取）
  引用层  知识库 / 评分量表 / 题库 —— 正文里那张「按需加载规则」表说了何时读，由 read_skill_file 取

和课上版本的差别：课上先用关键词规则命中，规则给不出结论时才让模型兜底；
这里把「要不要用技能、用哪一个」整个交给模型——索引常驻在 system 里，
模型自己判断需要时调 `load_skill` 取正文。少一层规则，多一步模型决策，
代价是多一次工具往返，换来的是「什么时候该读哪份技能」不必预先写死。
"""

from __future__ import annotations

import os
import re
from pathlib import Path

# 工程技能目录默认指向 .trae/skills（本产品的工程级技能约定），可用环境变量覆盖。
_DEFAULT = Path(__file__).resolve().parents[1] / ".trae" / "skills"

_FRONT = re.compile(r"^---\r?\n(.*?)\r?\n---\r?\n?(.*)$", re.S)


def skills_dir() -> Path:
    return Path(os.getenv("SKILLS_DIR") or _DEFAULT)


def _parse(text: str) -> tuple[dict, str]:
    """解析 SKILL.md 的 frontmatter 与正文。格式不对就返回空 dict，不抛异常。"""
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
    """扫描目录：每个子目录一个技能，缺 SKILL.md 就跳过（不让一个坏目录拖垮整张表）。"""
    out: list[dict] = []
    root = skills_dir()
    if not root.exists():
        return out
    for p in sorted(root.iterdir()):
        f = p / "SKILL.md"
        if not p.is_dir() or not f.exists():
            continue
        meta, body = _parse(f.read_text(encoding="utf-8"))
        out.append({
            "name": meta.get("name") or p.name,
            "description": meta.get("description", ""),
            "when_to_use": meta.get("when_to_use", ""),
            "version": meta.get("version", "1"),
            "body": body,
            "path": f,
        })
    return out


def index_block() -> str:
    """常驻索引：一行一个技能。这是每轮都要付的钱，所以要短。"""
    items = list_skills()
    if not items:
        return ""
    lines = ["【可用技能】需要时调用 load_skill 取它的完整流程："]
    for s in items:
        hint = s["when_to_use"] or s["description"]
        lines.append(f"- {s['name']}：{s['description']}｜何时用：{hint}")
    return "\n".join(lines)


def load(name: str) -> str:
    """加载正文。找不到就返回空串——调用方据此判断「技能不存在」，不要抛异常把对话带崩。"""
    for s in list_skills():
        if s["name"] == name:
            return s["body"].strip()
    return ""


# 单次返回的字符上限：知识库文件是长文，全塞进窗口会挤掉对话本身。
MAX_FILE_CHARS = 20_000


def read_file(name: str, rel_path: str) -> str:
    """读技能目录内的引用文件（第三层）。

    rel_path 相对**该技能目录**解析，所以：

      references/evaluation-rubric.md                本技能内的文件
      ../<另一个技能>/references/x.md                跨技能借一份文件

    两道限制，缺一不可：
      1. 技能必须存在——不让 name 被当成任意路径用；
      2. 最终路径必须仍落在**技能根目录内**——拦掉 `../` 逃逸，
         否则模型一句话就能读走仓库里别处的文件。
    越界、不存在、读失败都返回空串，由调用方转成「读不到」告诉模型。
    """
    skill = next((s for s in list_skills() if s["name"] == name), None)
    if skill is None:
        return ""
    root = skills_dir().resolve()
    target = (skill["path"].parent.resolve() / str(rel_path).strip()).resolve()
    try:
        target.relative_to(root)
    except ValueError:
        return ""
    if not target.is_file():
        return ""
    try:
        return target.read_text(encoding="utf-8", errors="replace")[:MAX_FILE_CHARS]
    except OSError:
        return ""

