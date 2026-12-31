"""
技能注册表：渐进式披露的两层实现。

  索引层  name + description + when_to_use  —— 常驻 system prompt，每条约 45 tokens
  正文层  步骤 / 输出格式 / 自检 / 常见坑    —— 命中了才加载，每条约 450 tokens

为什么先规则匹配、再让模型兜底：
  关键词命中零成本、可解释，能覆盖「核实 / 验证 / 真的吗」这类意图明确的问题。
  只有规则给不出结论时才值得花一次 LLM 调用去选。

为什么不把索引写成「帮助用户完成各类分析任务」：
  它是给模型看的**触发条件**，写得越具体（含用户真会说的词）命中越准。
"""

import re
from pathlib import Path

SKILLS_DIR = Path(__file__).parent
_FRONT = re.compile(r"^---\n(.*?)\n---\n?(.*)$", re.S)


def _parse(text: str) -> tuple[dict, str]:
    """解析 SKILL.md 的 frontmatter。格式不对就返回空 dict，不抛异常拖垮整张表。"""
    match = _FRONT.match(text)
    if not match:
        return {}, text
    meta = {}
    for line in match.group(1).splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            meta[key.strip()] = value.strip()
    return meta, match.group(2)


def _load_one(path: Path) -> dict:
    meta, body = _parse((path / "SKILL.md").read_text(encoding="utf-8"))
    return {
        "name": meta.get("name") or path.name,
        "description": meta.get("description", ""),
        "when_to_use": meta.get("when_to_use", ""),
        "triggers": [t for t in re.split(r"[,，、\s]+", meta.get("triggers", "")) if t],
        "body": body.strip(),
    }


def list_skills() -> list[dict]:
    """扫描目录：一个子目录一个技能，缺 SKILL.md 就跳过。"""
    return [
        _load_one(p)
        for p in sorted(SKILLS_DIR.iterdir())
        if p.is_dir() and (p / "SKILL.md").exists()
    ]


def index_block() -> str:
    """常驻索引：一行一个技能。这是每轮请求都要付的 token，必须短。"""
    items = list_skills()
    if not items:
        return ""
    lines = ["【可用技能】（命中时我会展开成完整流程，未命中就不展开）"]
    lines += [f"- {s['name']}：{s['description']}｜何时用：{s['when_to_use']}"
              for s in items]
    return "\n".join(lines)


def match(question: str) -> list[str]:
    """规则匹配：按命中的触发词个数排序。命中多个时全返回，由调用方决定加载几个。"""
    question = question or ""
    scored = []
    for skill in list_skills():
        score = sum(1 for t in skill["triggers"] if t in question)
        if score:
            scored.append((skill["name"], score))
    scored.sort(key=lambda pair: pair[1], reverse=True)
    return [name for name, _ in scored]


def load(name: str) -> str:
    """加载正文。找不到返回空串——调用方据此判断，不要抛异常把对话带崩。"""
    for skill in list_skills():
        if skill["name"] == name:
            return skill["body"]
    return ""


def resolve(question: str, max_skills: int = 1) -> tuple[list[str], str]:
    """匹配并展开：返回 (实际加载成功的技能名, 要拼进 system prompt 的正文)。"""
    blocks, loaded = [], []
    for name in match(question)[:max_skills]:
        body = load(name)
        if body:
            loaded.append(name)
            blocks.append(f"## 已加载技能：{name}\n\n{body}")
    return loaded, "\n\n".join(blocks)
