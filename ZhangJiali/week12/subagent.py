"""子代理：同构循环、隔离上下文、工具白名单、结果回传。"""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta
from typing import Any

from skill_loader import TOOL_SPECS, discover_skills, dispatch_tool

MAX_DEPTH = 1
MAX_TRAINS_IN_ANSWER = 6

SUBAGENT_SPECS = {
    "station-scout": {
        "description": "核对出发站和到达站的车站代码。只做站名侦察，不查余票。",
        "allowed_tools": ["load_skill", "run_skill_cli"],
        "max_steps": 5,
    },
    "ticket-scout": {
        "description": "按 12306-skill 查询指定日期的余票，并返回车次摘要。",
        "allowed_tools": ["load_skill", "run_skill_cli"],
        "max_steps": 5,
    },
}


def parse_trip(text: str) -> dict[str, str]:
    from_station, to_station = "北京", "上海"
    cleaned = text
    for word in ("查询", "查一下", "帮我查", "看看", "核对", "今天", "明天", "后天", "从"):
        cleaned = cleaned.replace(word, "")
    matched = re.search(r"([\u4e00-\u9fff]{2,8})到([\u4e00-\u9fff]{2,8})", cleaned)
    if matched:
        from_station, to_station = matched.group(1), matched.group(2)
        for suffix in ("的车站代码", "车站代码", "的火车票", "火车票", "余票", "高铁", "车票", "的车站"):
            if to_station.endswith(suffix):
                to_station = to_station[: -len(suffix)]
    date_word = "明天"
    if "今天" in text:
        date_word = "今天"
    elif "后天" in text:
        date_word = "后天"
    date_matched = re.search(r"\d{4}-\d{2}-\d{2}", text)
    return {
        "from_station": from_station or "北京",
        "to_station": to_station or "上海",
        "date_word": date_word,
        "explicit_date": date_matched.group(0) if date_matched else "",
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


def child_tool_specs(allowed_tools: list[str]) -> list[dict[str, Any]]:
    return [tool for tool in TOOL_SPECS if tool["name"] in allowed_tools]


def dispatch_child_tool(name: str, arguments: dict[str, Any], allowed_tools: list[str]) -> dict[str, Any]:
    """白名单外的工具直接拒绝，子代理看不到也不能调用主代理的派发工具。"""
    if name not in allowed_tools:
        return {"ok": False, "error": f"子代理无权调用工具：{name}"}
    return dispatch_tool(name, arguments)


def mock_station_step(task: str, catalog: list[dict[str, str]], observations: list[dict[str, Any]]) -> dict[str, Any]:
    trip = parse_trip(task)
    skill_obs = last_observation(observations, "skill")
    from_obs = last_observation(observations, "from_station")
    to_obs = last_observation(observations, "to_station")

    if skill_obs is None:
        matched = next((item for item in catalog if "12306" in item["name"]), None)
        if matched is None:
            return {"type": "finish", "thought": "没有 12306 技能。", "answer": "无法核对车站代码。"}
        return {
            "type": "action",
            "thought": "先加载 12306-skill，再按正文搜索车站代码。",
            "tool_name": "load_skill",
            "arguments": {"name": matched["name"]},
            "kind": "skill",
        }
    if not skill_obs.get("ok"):
        return {"type": "finish", "thought": "技能加载失败。", "answer": skill_obs.get("error", "加载失败")}
    if from_obs is None:
        return {
            "type": "action",
            "thought": f"搜索出发站 {trip['from_station']} 的电报码。",
            "tool_name": "run_skill_cli",
            "arguments": {"skill_name": skill_obs["name"], "args": ["search-stations", trip["from_station"]]},
            "kind": "from_station",
        }
    if to_obs is None:
        return {
            "type": "action",
            "thought": f"搜索到达站 {trip['to_station']} 的电报码。",
            "tool_name": "run_skill_cli",
            "arguments": {"skill_name": skill_obs["name"], "args": ["search-stations", trip["to_station"]]},
            "kind": "to_station",
        }

    from_text = from_obs.get("output") or from_obs.get("error") or "未找到"
    to_text = to_obs.get("output") or to_obs.get("error") or "未找到"
    answer = (
        f"出发站 {trip['from_station']}：\n{from_text}\n\n"
        f"到达站 {trip['to_station']}：\n{to_text}"
    )
    return {"type": "finish", "thought": "两个站名都已核对。", "answer": answer}


def mock_ticket_step(task: str, catalog: list[dict[str, str]], observations: list[dict[str, Any]]) -> dict[str, Any]:
    trip = parse_trip(task)
    skill_obs = last_observation(observations, "skill")
    time_obs = last_observation(observations, "time")
    ticket_obs = last_observation(observations, "tickets")

    if skill_obs is None:
        matched = next((item for item in catalog if "12306" in item["name"]), None)
        if matched is None:
            return {"type": "finish", "thought": "没有 12306 技能。", "answer": "无法查询余票。"}
        return {
            "type": "action",
            "thought": "先加载 12306-skill，再按正文查询余票。",
            "tool_name": "load_skill",
            "arguments": {"name": matched["name"]},
            "kind": "skill",
        }
    if not skill_obs.get("ok"):
        return {"type": "finish", "thought": "技能加载失败。", "answer": skill_obs.get("error", "加载失败")}
    if trip["explicit_date"] == "" and time_obs is None:
        return {
            "type": "action",
            "thought": "日期要写成 YYYY-MM-DD，先取当前日期。",
            "tool_name": "run_skill_cli",
            "arguments": {"skill_name": skill_obs["name"], "args": ["get-current-time"]},
            "kind": "time",
        }
    if ticket_obs is None:
        today = (time_obs or {}).get("output") or datetime.now().strftime("%Y-%m-%d")
        train_date = resolve_date(trip["date_word"], trip["explicit_date"], today.strip())
        return {
            "type": "action",
            "thought": "按技能命令查询余票。",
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
            "thought": "查票失败，不能编造车次。",
            "answer": f"查询余票失败：{ticket_obs.get('error')}",
        }
    output = ticket_obs.get("output") or ""
    if not output or output.startswith("Error:"):
        return {"type": "finish", "thought": "没有可用车次。", "answer": output or "没有查到余票。"}
    return {
        "type": "finish",
        "thought": "已经拿到余票，整理成摘要回传给主代理。",
        "answer": summarize_tickets(output),
    }


def mock_child_step(name: str, task: str, catalog: list[dict[str, str]], observations: list[dict[str, Any]]) -> dict[str, Any]:
    if name == "station-scout":
        return mock_station_step(task, catalog, observations)
    if name == "ticket-scout":
        return mock_ticket_step(task, catalog, observations)
    return {"type": "finish", "thought": "未知子代理。", "answer": f"未知子代理：{name}"}


def run_subagent(name: str, task: str, depth: int = 1) -> dict[str, Any]:
    """
    子代理内部仍是同一套循环：思考 -> 调工具 -> 观察 -> 再思考。
    它从自己的任务文本起步，不继承主代理对话。
    """
    spec = SUBAGENT_SPECS.get(name)
    if spec is None:
        return {"ok": False, "name": name, "error": f"未知子代理：{name}", "answer": ""}
    if depth > MAX_DEPTH:
        return {"ok": False, "name": name, "error": f"超过最大派发深度 {MAX_DEPTH}", "answer": ""}

    catalog = discover_skills()
    allowed = list(spec["allowed_tools"])
    print(f"\n----- 子代理 {name} 开始 -----")
    print(f"任务：{task}")
    print(f"深度：{depth} / 最大 {MAX_DEPTH}")
    print("可见工具（白名单）：")
    for tool in child_tool_specs(allowed):
        print(f"  - {tool['name']}: {tool['description']}")
    print("上下文：只包含本任务，不带主代理历史。")

    observations: list[dict[str, Any]] = []
    for step in range(1, int(spec["max_steps"]) + 1):
        decision = mock_child_step(name, task, catalog, observations)
        print(f"\n  [子代理 {name} 第 {step} 步] {decision.get('thought', '')}")
        print(f"  类型：{decision['type']}")
        if decision["type"] == "finish":
            answer = decision["answer"]
            print(f"----- 子代理 {name} 结束 -----")
            return {
                "ok": True,
                "name": name,
                "task": task,
                "answer": answer,
                "steps": step,
                "allowed_tools": allowed,
            }

        print(f"  调用：{decision['tool_name']} {decision.get('arguments')}")
        result = dispatch_child_tool(decision["tool_name"], decision.get("arguments") or {}, allowed)
        result["kind"] = decision.get("kind")
        observations.append(result)
        shown = dict(result)
        if shown.get("kind") == "skill" and shown.get("body"):
            body = shown["body"]
            shown["body"] = body[:240] + ("..." if len(body) > 240 else "")
        if shown.get("kind") == "tickets" and shown.get("output"):
            shown["output"] = summarize_tickets(shown["output"])
        print("  观察：")
        print(json.dumps(shown, ensure_ascii=False, indent=2))

    return {
        "ok": False,
        "name": name,
        "task": task,
        "answer": "子代理达到最大步数，仍未完成。",
        "steps": spec["max_steps"],
        "allowed_tools": allowed,
    }


PARENT_TOOL_SPECS = [
    {
        "name": "dispatch_subagent",
        "description": "派发一个子代理去完成独立子任务。子代理有自己的上下文和工具白名单，完成后只把最终结果交回。",
        "parameters": {
            "name": "子代理名，例如 station-scout 或 ticket-scout",
            "task": "交给子代理的任务文本",
        },
    }
]


def dispatch_subagent(name: str, task: str, depth: int = 1) -> dict[str, Any]:
    result = run_subagent(name, task, depth=depth)
    if not result.get("ok"):
        return {"ok": False, "error": result.get("error") or result.get("answer"), "name": name}
    return {
        "ok": True,
        "name": result["name"],
        "task": result["task"],
        "answer": result["answer"],
        "steps": result["steps"],
    }
