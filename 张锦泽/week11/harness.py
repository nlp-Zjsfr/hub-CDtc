"""A small skill harness: discover -> load Markdown -> dispatch trusted tool -> save."""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

SKILLS = Path(__file__).resolve().parent / "skills"


def load_skill(directory):
    document = (directory / "SKILL.md").read_text(encoding="utf-8")
    parts = document.split("---", 2)
    if len(parts) != 3 or parts[0].strip() or not parts[2].strip():
        raise ValueError(f"无效 SKILL.md：{directory.name}")
    metadata = {}
    for line in parts[1].splitlines():
        if not line.strip():
            continue
        key, sep, value = line.partition(":")
        if not sep or key.strip() in metadata:
            raise ValueError(f"无效 Skill 元数据：{line}")
        metadata[key.strip()] = value.strip()
    if (set(metadata) != {"name", "description"} or not metadata["description"]
            or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", metadata["name"])
            or metadata["name"] != directory.name):
        raise ValueError(f"无效 Skill 元数据：{directory.name}")
    return {"directory": directory, "name": metadata["name"],
            "description": metadata["description"], "instructions": parts[2].strip()}


def discover(root=SKILLS):
    skills = {}
    for path in sorted(root.glob("*/SKILL.md")):
        skill = load_skill(path.parent)
        skills[skill["name"]] = skill
    return skills


def run(skill, data_path):
    # The entry point is deliberately fixed. Do not execute arbitrary commands
    # from Skill Markdown, user data or model outputs.
    entry = skill["directory"] / "scripts" / "run.py"
    if not entry.is_file():
        raise ValueError("Skill 缺少 scripts/run.py")
    # Only run locally authored trusted skills from the project directory.
    process = subprocess.run(
        [sys.executable, "-X", "utf8", str(entry), str(data_path.resolve())],
        capture_output=True, text=True, encoding="utf-8", timeout=30,
    )
    if process.returncode:
        raise RuntimeError(process.stderr.strip() or "Skill 执行失败")
    return process.stdout


SKILL_TOOL = {
    "type": "function", "function": {
        "name": "run_skill",
        "description": "Execute the selected local performance comparison skill on the supplied input file.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    }
}


def chat_complete(messages, tools, tool_choice):
    key, model = os.getenv("OPENAI_API_KEY"), os.getenv("OPENAI_MODEL")
    if not key or not model:
        raise RuntimeError("模型模式需要配置 OPENAI_API_KEY 和 OPENAI_MODEL")
    base = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    if not base.startswith("https://"):
        raise ValueError("OPENAI_BASE_URL 必须使用 HTTPS")
    payload = {"model": model, "messages": messages,
               "tools": tools, "tool_choice": tool_choice}
    request = Request(base + "/chat/completions",
                      data=json.dumps(payload).encode("utf-8"),
                      headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
    try:
        with urlopen(request, timeout=120) as response:
            return json.load(response)["choices"][0]["message"]
    except HTTPError as exc:
        raise RuntimeError(f"模型请求失败：HTTP {exc.code}") from exc
    except URLError as exc:
        raise RuntimeError("连接模型服务失败") from exc


def run_with_model(skill, data_path, complete=chat_complete):
    """Load skill instructions into model context, then dispatch a real tool call."""
    messages = [
        {"role": "system", "content": skill["instructions"] +
         "\n必须调用 run_skill 执行指标计算。工具报告为唯一数据来源，不自行补造指标。"},
        {"role": "user", "content": "请对比已提供的两个版本并执行 Skill，最后简述待复核项。"},
    ]
    message = complete(messages, [SKILL_TOOL], "required")
    calls = message.get("tool_calls") or []
    if len(calls) != 1:
        raise RuntimeError("预期一个 run_skill 调用")
    call = calls[0]
    function = call.get("function", {})
    if (call.get("type") != "function" or function.get("name") != "run_skill"
            or json.loads(function.get("arguments", "")) != {} or not call.get("id")):
        raise RuntimeError("不允许的工具调用")
    report = run(skill, data_path)
    messages += [
        {"role": "assistant", "content": message.get("content"), "tool_calls": calls},
        {"role": "tool", "tool_call_id": call["id"], "content": report},
    ]
    # The tool report remains authoritative, irrespective of the model wording.
    final = complete(messages, [SKILL_TOOL], "none")
    summary = final.get("content")
    if not isinstance(summary, str) or not summary.strip():
        raise RuntimeError("模型未返回摘要")
    return report, summary


def main():
    parser = argparse.ArgumentParser(description="本地 Skill Harness")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--agent", action="store_true", help="可选：把 Skill 指令加载到真实模型上下文并执行工具调用")
    parser.add_argument("--skill", default="performance-version-compare")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        skills = discover()
        if args.list:
            for name, skill in skills.items():
                print(f"{name}: {skill['description']}")
            return 0
        if not args.input:
            parser.error("请指定 --input")
        if args.skill not in skills:
            raise ValueError(f"找不到 Skill：{args.skill}")
        skill = skills[args.skill]
        print(f"[harness] 已加载 {skill['name']} / {len(skill['instructions'])} 字符", file=sys.stderr)
        print(f"[harness] Skill 指令：\n{skill['instructions']}", file=sys.stderr)
        if args.agent:
            report, summary = run_with_model(skill, args.input)
            print("[模型摘要（以工具报告为准）] " + summary, file=sys.stderr)
        else:
            report = run(skill, args.input)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(report, encoding="utf-8")
            print(f"[harness] 已保存：{args.output}", file=sys.stderr)
        print(report, end="")
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        print(f"失败：{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
