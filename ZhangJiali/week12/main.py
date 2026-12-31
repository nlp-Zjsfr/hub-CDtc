"""
第 12 周作业：在 harness 中派发 subagent。

主代理只负责拆任务、派发子代理、回收结果。
查车站和查余票分别交给 station-scout、ticket-scout。
子代理内部复用同一套循环，但上下文隔离，且只能使用白名单工具。
模型决策仍用模拟规则，因此不需要 API Key。
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from subagent import PARENT_TOOL_SPECS, SUBAGENT_SPECS, dispatch_subagent, parse_trip


DEFAULT_QUESTION = "查询明天北京到上海的火车票，并核对出发站和到达站代码"
MAX_STEPS = 4


def last_observation(observations: list[dict[str, Any]], name: str) -> dict[str, Any] | None:
    for item in reversed(observations):
        if item.get("name") == name:
            return item
    return None


def mock_parent_step(question: str, observations: list[dict[str, Any]]) -> dict[str, Any]:
    """
    模拟主代理决策。

    真实接入时，把用户问题、子代理清单和已回收的子代理结果发给模型，
    让它决定继续派发还是结束。
    """
    trip = parse_trip(question)
    station_obs = last_observation(observations, "station-scout")
    ticket_obs = last_observation(observations, "ticket-scout")

    if station_obs is None:
        return {
            "type": "action",
            "thought": "主代理不直接查 12306。先派 station-scout 核对站名和电报码。",
            "tool_name": "dispatch_subagent",
            "arguments": {
                "name": "station-scout",
                "task": f"核对{trip['from_station']}到{trip['to_station']}的车站代码",
            },
        }

    if ticket_obs is None:
        return {
            "type": "action",
            "thought": "站名已经核对。再派 ticket-scout 查询余票，主代理自己不跑查票命令。",
            "tool_name": "dispatch_subagent",
            "arguments": {
                "name": "ticket-scout",
                "task": question,
            },
        }

    station_text = station_obs.get("answer") or station_obs.get("error") or "车站侦察失败"
    ticket_text = ticket_obs.get("answer") or ticket_obs.get("error") or "余票查询失败"
    answer = (
        f"主代理已派发两个子代理完成「{question}」。\n\n"
        f"【车站侦察 station-scout】\n{station_text}\n\n"
        f"【余票查询 ticket-scout】\n{ticket_text}\n\n"
        "以上结果由子代理回传，主代理只做汇总。余票以 12306 当时数据为准。"
    )
    return {
        "type": "finish",
        "thought": "两个子代理都已返回，可以汇总给用户。",
        "answer": answer,
    }


def run_harness(question: str, max_steps: int = MAX_STEPS) -> dict[str, Any]:
    print("=== 主代理可派发的子代理 ===")
    for name, spec in SUBAGENT_SPECS.items():
        print(f"- {name}: {spec['description']}")
        print(f"  白名单：{spec['allowed_tools']}")

    print("\n=== 主代理工具 ===")
    for tool in PARENT_TOOL_SPECS:
        print(f"- {tool['name']}: {tool['description']}")
        print(f"  参数：{tool['parameters']}")

    print(f"\n=== 用户问题 ===\n{question}")

    observations: list[dict[str, Any]] = []
    trace: list[dict[str, Any]] = []

    for step in range(1, max_steps + 1):
        decision = mock_parent_step(question, observations)
        print(f"\n=== 主代理第 {step} 步：模型决策（模拟） ===")
        print(f"思考：{decision.get('thought', '')}")
        print(f"类型：{decision['type']}")

        if decision["type"] == "finish":
            answer = decision["answer"]
            trace.append({"step": step, "decision": decision})
            print("\n=== 最终回答 ===")
            print(answer)
            return {"question": question, "answer": answer, "trace": trace}

        print(f"调用：{decision['tool_name']} {decision.get('arguments')}")
        arguments = decision.get("arguments") or {}
        result = dispatch_subagent(str(arguments.get("name", "")), str(arguments.get("task", "")))
        observations.append(result)
        trace.append({"step": step, "decision": decision, "observation": result})

        print("\n主代理收到的子代理回传：")
        shown = {
            "ok": result.get("ok"),
            "name": result.get("name"),
            "steps": result.get("steps"),
            "answer": result.get("answer") or result.get("error"),
        }
        print(json.dumps(shown, ensure_ascii=False, indent=2))

    fallback = "已达到最大步数，仍未形成最终回答。"
    print("\n=== 最终回答 ===")
    print(fallback)
    return {"question": question, "answer": fallback, "trace": trace}


def main() -> None:
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="在 harness 中派发子代理的教学程序")
    parser.add_argument("question", nargs="?", default=DEFAULT_QUESTION, help="要问的问题")
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    args = parser.parse_args()
    run_harness(args.question, max_steps=args.max_steps)


if __name__ == "__main__":
    main()
