"""
第 11 周作业：制作技能，并用一套最小 harness 调用它。

Harness 先只把技能清单（name + description）交给模型；
模型点名后再加载完整 SKILL.md，然后按正文里的命令去跑 12306 CLI。
模型决策仍用 mock_model_step() 模拟，因此不需要 API Key。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timedelta
from typing import Any

from skill_loader import TOOL_SPECS, discover_skills, dispatch_tool


DEFAULT_QUESTION = "查询明天北京到上海的火车票"
MAX_STEPS = 5
MAX_TRAINS_IN_ANSWER = 8


def parse_trip(question: str) -> dict[str, str]:
    """从问句里抽出出发站、到达站和日期词。抽不到就用练习默认值。"""
    text = question.strip()
    from_station, to_station = "北京", "上海"
    cleaned = text
    for word in ("查询", "查一下", "帮我查", "看看", "今天", "明天", "后天", "从"):
        cleaned = cleaned.replace(word, "")
    matched = re.search(r"([\u4e00-\u9fff]{2,8})到([\u4e00-\u9fff]{2,8})", cleaned)
    if matched:
        from_station, to_station = matched.group(1), matched.group(2)
        for suffix in ("的火车票", "火车票", "余票", "高铁", "车票"):
            if to_station.endswith(suffix):
                to_station = to_station[: -len(suffix)]

    date_word = "明天"
    if "今天" in text:
        date_word = "今天"
    elif "后天" in text:
        date_word = "后天"
    date_matched = re.search(r"\d{4}-\d{2}-\d{2}", text)
    explicit_date = date_matched.group(0) if date_matched else ""
    return {
        "from_station": from_station or "北京",
        "to_station": to_station or "上海",
        "date_word": date_word,
        "explicit_date": explicit_date,
    }


def resolve_date(date_word: str, explicit_date: str, today: str) -> str:
    if explicit_date:
        return explicit_date
    base = datetime.strptime(today, "%Y-%m-%d")
    offset = {"今天": 0, "明天": 1, "后天": 2}.get(date_word, 1)
    return (base + timedelta(days=offset)).strftime("%Y-%m-%d")


def last_observation(observations: list[dict[str, Any]], kind: str) -> dict[str, Any] | None:
    for item in reversed(observations):
        if item.get("kind") == kind:
            return item
    return None


def summarize_tickets(output: str, limit: int = MAX_TRAINS_IN_ANSWER) -> str:
    lines = [line for line in output.splitlines() if line.strip()]
    kept: list[str] = []
    trains = 0
    for line in lines:
        if line.startswith("[") and "]" in line:
            if trains >= limit:
                kept.append("... 其余车次已省略。")
                break
            trains += 1
        kept.append(line)
    return "\n".join(kept)


def mock_model_step(question: str, catalog: list[dict[str, str]], observations: list[dict[str, Any]]) -> dict[str, Any]:
    """
    模拟模型每一步的决策。

    真实接入时，把 question、技能清单、TOOL_SPECS 和已有 observations 发给模型。
    清单阶段只能看到 name 和 description；完整技能正文要等 load_skill 之后才出现。
    """
    trip = parse_trip(question)
    skill_obs = last_observation(observations, "skill")
    time_obs = last_observation(observations, "time")
    ticket_obs = last_observation(observations, "tickets")

    if skill_obs is None:
        matched = next((item for item in catalog if "火车" in item["description"] or "12306" in item["name"]), None)
        if matched is None:
            return {
                "type": "finish",
                "thought": "技能清单里没有能查火车票的技能。",
                "answer": "当前没有可用的火车票查询技能。",
            }
        return {
            "type": "action",
            "thought": f"用户要查火车票。清单里的 {matched['name']} 描述匹配，先加载完整技能说明。",
            "tool_name": "load_skill",
            "arguments": {"name": matched["name"]},
            "kind": "skill",
        }

    if not skill_obs.get("ok"):
        return {
            "type": "finish",
            "thought": "技能加载失败，应如实说明。",
            "answer": f"没能加载技能：{skill_obs.get('error')}",
        }

    if trip["explicit_date"] == "" and time_obs is None:
        return {
            "type": "action",
            "thought": "技能正文要求日期写成 YYYY-MM-DD。先按技能命令取当前日期，再换算明天。",
            "tool_name": "run_skill_cli",
            "arguments": {"skill_name": skill_obs["name"], "args": ["get-current-time"]},
            "kind": "time",
        }

    if ticket_obs is None:
        today = (time_obs or {}).get("output") or datetime.now().strftime("%Y-%m-%d")
        train_date = resolve_date(trip["date_word"], trip["explicit_date"], today.strip())
        return {
            "type": "action",
            "thought": "已读到技能里的 query-tickets 命令，按出发站、到达站和日期查询余票。",
            "tool_name": "run_skill_cli",
            "arguments": {
                "skill_name": skill_obs["name"],
                "args": [
                    "query-tickets",
                    "--from",
                    trip["from_station"],
                    "--to",
                    trip["to_station"],
                    "--date",
                    train_date,
                ],
            },
            "kind": "tickets",
        }

    if not ticket_obs.get("ok"):
        return {
            "type": "finish",
            "thought": "查票命令失败，不能编造车次。",
            "answer": f"按技能查询余票失败：{ticket_obs.get('error')}",
        }

    output = ticket_obs.get("output") or ""
    if not output or output.startswith("Error:"):
        return {
            "type": "finish",
            "thought": "接口没有给出可用车次。",
            "answer": output or "没有查到余票。",
        }

    answer = (
        f"已按 12306-skill 查询「{question}」。下面是部分实时余票：\n\n"
        f"{summarize_tickets(output)}\n\n"
        "以上结果来自本次技能命令输出，余票以 12306 当时数据为准。"
    )
    return {
        "type": "finish",
        "thought": "已经拿到技能命令返回的余票，可以据此整理回答。",
        "answer": answer,
    }


def run_harness(question: str, max_steps: int = MAX_STEPS) -> dict[str, Any]:
    catalog = discover_skills()
    print("=== 提供给模型的技能清单（仅 name + description） ===")
    if not catalog:
        print("（没有发现任何技能）")
    for skill in catalog:
        print(f"- {skill['name']}: {skill['description']}")

    print("\n=== 提供给模型的工具 ===")
    for tool in TOOL_SPECS:
        print(f"- {tool['name']}: {tool['description']}")
        print(f"  参数：{tool['parameters']}")

    print(f"\n=== 用户问题 ===\n{question}")

    observations: list[dict[str, Any]] = []
    trace: list[dict[str, Any]] = []

    for step in range(1, max_steps + 1):
        decision = mock_model_step(question, catalog, observations)
        print(f"\n=== 第 {step} 步：模型决策（模拟） ===")
        print(f"思考：{decision.get('thought', '')}")
        print(f"类型：{decision['type']}")

        if decision["type"] == "finish":
            answer = decision["answer"]
            trace.append({"step": step, "decision": decision})
            print("\n=== 最终回答 ===")
            print(answer)
            return {"question": question, "answer": answer, "trace": trace}

        print(f"调用：{decision['tool_name']} {decision.get('arguments')}")
        result = dispatch_tool(decision["tool_name"], decision.get("arguments") or {})
        result["kind"] = decision.get("kind")
        observations.append(result)
        trace.append({"step": step, "decision": decision, "observation": result})

        print("观察：")
        shown = dict(result)
        if shown.get("kind") == "skill" and shown.get("body"):
            body = shown["body"]
            shown["body"] = body[:400] + ("..." if len(body) > 400 else "")
            shown["note"] = "完整 SKILL.md 已加载，这里只打印前 400 字。"
        if shown.get("kind") == "tickets" and shown.get("output"):
            shown["output"] = summarize_tickets(shown["output"])
            shown["note"] = "完整余票已返回，这里只打印前若干趟。"
        print(json.dumps(shown, ensure_ascii=False, indent=2))

    fallback = "已达到最大步数，仍未形成最终回答。"
    print("\n=== 最终回答 ===")
    print(fallback)
    return {"question": question, "answer": fallback, "trace": trace}


def main() -> None:
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="加载技能并调用 12306 CLI 的教学 harness")
    parser.add_argument("question", nargs="?", default=DEFAULT_QUESTION, help="要问的问题")
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    args = parser.parse_args()
    run_harness(args.question, max_steps=args.max_steps)


if __name__ == "__main__":
    main()
