"""扫描元数据 → 匹配任务 → 读取技能正文 → 执行笔记规则。"""
from dataclasses import dataclass
import json
from pathlib import Path
import re

from study_notes import make_notes, read_source


@dataclass
class Skill:
    path: Path
    name: str
    description: str
    when_to_use: str
    triggers: tuple[str, ...]


def scan(root):
    for path in sorted(root.glob("*/SKILL.md")):
        with path.open(encoding="utf-8-sig") as stream:
            if stream.readline().strip() != "---":
                raise ValueError(f"技能缺少元数据：{path.name}")
            fields = {}
            for line in stream:
                if line.strip() == "---":
                    break
                key, _, value = line.partition(":")
                fields[key.strip()] = value.strip()
            else:
                raise ValueError("技能元数据缺少结束标记")
        triggers = tuple(x.strip() for x in fields["triggers"].split(",") if x.strip())
        yield Skill(path, fields["name"], fields["description"], fields["when_to_use"], triggers)


def load(skill):
    body = skill.path.read_text(encoding="utf-8-sig").split("---", 2)[2].strip()
    config = re.search(r"```json\s*(.*?)\s*```", body, re.S)
    if not config:
        raise ValueError("SKILL.md 缺少离线规则")
    rules = json.loads(config[1])
    if not 1 <= rules["points"] <= 8 or not 1 <= rules["questions"] <= 20:
        raise ValueError("要点数应为 1–8，题数应为 1–20")
    return rules, body.replace(config[0], "")


def run(source, task, pages=None, model=None, root=None):
    index = list(scan(root or Path(__file__).parent / "skills"))
    for skill in index:
        print(f"[索引] {skill.name} · {skill.description}")
    chosen = next((s for s in index if any(t in task for t in s.triggers)), None)
    if not chosen:
        print("[路由] 未命中，未加载正文，也未读取学习材料。")
        return None
    if chosen.name != "study_notes":
        raise ValueError("当前只支持 study_notes")
    rules, prompt = load(chosen)
    print(f"[加载] {chosen.path.parent.name}/SKILL.md · 已读取正文和离线规则")
    sections = read_source(source, pages)
    print(f"[执行] {len(sections)} 个片段 · {model or '离线摘记'}")
    return make_notes(source, sections, rules, prompt, task, model)
