"""发现技能、解析 SKILL.md，并按技能说明执行命令。"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

SKILLS_DIR = Path(__file__).resolve().parent / "skills"
FRONTMATTER = re.compile(r"^---\s*\n(.*?)\n---\s*\n(.*)$", re.DOTALL)


def _parse_skill_md(text: str) -> dict[str, str]:
    """只取出 name、description 和正文。目录阶段只用前两项。"""
    matched = FRONTMATTER.match(text.strip() + "\n")
    if not matched:
        raise ValueError("SKILL.md 缺少 YAML 头")
    meta: dict[str, str] = {}
    for line in matched.group(1).splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        meta[key.strip()] = value.strip()
    name = meta.get("name", "").strip()
    description = meta.get("description", "").strip()
    if not name or not description:
        raise ValueError("SKILL.md 必须包含 name 和 description")
    return {"name": name, "description": description, "body": matched.group(2).strip()}


def discover_skills(skills_dir: Path = SKILLS_DIR) -> list[dict[str, str]]:
    """扫描 skills/ 下的目录，只返回给模型看的技能清单。"""
    catalog = []
    if not skills_dir.exists():
        return catalog
    for skill_md in sorted(skills_dir.glob("*/SKILL.md")):
        parsed = _parse_skill_md(skill_md.read_text(encoding="utf-8"))
        catalog.append(
            {
                "name": parsed["name"],
                "description": parsed["description"],
                "path": str(skill_md.parent),
            }
        )
    return catalog


def load_skill(name: str, skills_dir: Path = SKILLS_DIR) -> dict[str, Any]:
    """按名称加载完整 SKILL.md。未点名之前，正文不会进入后续思考。"""
    for item in discover_skills(skills_dir):
        if item["name"] != name:
            continue
        skill_md = Path(item["path"]) / "SKILL.md"
        parsed = _parse_skill_md(skill_md.read_text(encoding="utf-8"))
        return {
            "ok": True,
            "name": parsed["name"],
            "description": parsed["description"],
            "body": parsed["body"],
            "path": item["path"],
        }
    return {"ok": False, "error": f"未找到技能：{name}"}


def run_skill_cli(skill_name: str, args: list[str], skills_dir: Path = SKILLS_DIR) -> dict[str, Any]:
    """在技能目录下执行 python scripts/cli.py ...，把标准输出当作观察。"""
    loaded = load_skill(skill_name, skills_dir)
    if not loaded.get("ok"):
        return loaded

    skill_dir = Path(loaded["path"])
    command = [sys.executable, "scripts/cli.py", *args]
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    try:
        completed = subprocess.run(
            command,
            cwd=skill_dir,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=40,
            env=env,
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "技能命令超时", "command": command}

    stdout = (completed.stdout or "").strip()
    stderr = (completed.stderr or "").strip()
    if completed.returncode != 0:
        return {
            "ok": False,
            "error": stderr or stdout or f"退出码 {completed.returncode}",
            "command": " ".join(command[1:]),
        }
    return {
        "ok": True,
        "command": "python " + " ".join(command[1:]),
        "output": stdout,
        "stderr": stderr,
    }


TOOL_SPECS = [
    {
        "name": "load_skill",
        "description": "按名称加载某个技能的完整 SKILL.md。只有清单匹配后才调用。",
        "parameters": {"name": "技能名，例如 12306-skill"},
    },
    {
        "name": "run_skill_cli",
        "description": "按已加载技能正文里的命令格式，执行对应 CLI。",
        "parameters": {
            "skill_name": "技能名",
            "args": "传给 scripts/cli.py 的参数列表",
        },
    },
]


def dispatch_tool(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    if name == "load_skill":
        return load_skill(str(arguments.get("name", "")))
    if name == "run_skill_cli":
        return run_skill_cli(
            str(arguments.get("skill_name", "")),
            list(arguments.get("args") or []),
        )
    return {"ok": False, "error": f"未知工具：{name}"}
