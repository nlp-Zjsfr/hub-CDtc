"""Skill 发现与按需加载器（渐进式披露：启动只读 name/description，命中后再读完整 SKILL.md）。"""

import re
from pathlib import Path

from config import SKILLS_DIR


def _parse_frontmatter(raw: str, fallback_name: str) -> tuple[dict, str]:
    """轻量解析 YAML frontmatter（无需额外安装 PyYAML）。"""
    m = re.match(r"^---\s*\n(.*?)\n---\s*\n?(.*)$", raw, re.S)
    if not m:
        return {"name": fallback_name, "description": "自定义复习生成技能"}, raw.strip()
    meta_block, body = m.group(1), m.group(2).strip()
    meta: dict[str, str] = {}
    for line in meta_block.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip().lower()] = v.strip().strip('"').strip("'")
    meta.setdefault("name", fallback_name)
    meta.setdefault("description", "自定义复习生成技能")
    return meta, body


def discover_skills(skills_dir: Path = SKILLS_DIR) -> dict[str, dict]:
    """
    扫描 skills/ 下的所有技能：
      - 标准目录形式：skills/<skill_name>/SKILL.md
      - 单文件便捷形式：skills/<skill_name>.md
    """
    found: dict[str, dict] = {}
    if not skills_dir.exists():
        return found

    for item in sorted(skills_dir.iterdir()):
        skill_file: Path | None = None
        fallback_name = item.stem
        if item.is_dir() and (item / "SKILL.md").is_file():
            skill_file = item / "SKILL.md"
            fallback_name = item.name
        elif item.is_file() and item.suffix.lower() == ".md" and item.name.lower() != "readme.md":
            skill_file = item
            fallback_name = item.stem
        if skill_file is None:
            continue

        raw = skill_file.read_text(encoding="utf-8", errors="replace")
        meta, body = _parse_frontmatter(raw, fallback_name)
        name = meta["name"]
        found[name] = {
            "name": name,
            "description": meta["description"],
            "path": str(skill_file),
            "body": body,
        }
    return found


def format_skills_prompt(skills_dir: Path = SKILLS_DIR) -> str:
    """只把 name + description 注入 System Prompt，控制上下文开销。"""
    skills = discover_skills(skills_dir)
    if not skills:
        return "（当前 skills/ 目录下暂无可用技能，请将你的 SKILL.md 放入 skills/<技能名>/SKILL.md）"
    lines = ["当前已发现的可用 Skills（如需按某技能规范生成内容，必须先调用 `load_skill` 读取其完整指令）："]
    for name, info in skills.items():
        lines.append(f"- `{name}`：{info['description']}")
    return "\n".join(lines)


def load_skill_content(skill_name: str, skills_dir: Path = SKILLS_DIR) -> dict:
    """按需加载指定 Skill 的完整正文指令。"""
    skills = discover_skills(skills_dir)
    if skill_name in skills:
        s = skills[skill_name]
        return {"ok": True, "name": s["name"], "path": s["path"], "instructions": s["body"]}
    # 容错：大小写或下划线/连字符模糊匹配
    norm = skill_name.strip().lower().replace("_", "-")
    for k, s in skills.items():
        if k.lower().replace("_", "-") == norm:
            return {"ok": True, "name": s["name"], "path": s["path"], "instructions": s["body"]}
    return {
        "ok": False,
        "error": f"未找到名为 `{skill_name}` 的 Skill。当前可用：{list(skills.keys())}",
    }
