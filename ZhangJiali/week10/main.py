"""
第 10 周作业：带联网搜索的简易 Agent。

循环是 ReAct：思考 -> 选工具 -> 观察 -> 再思考。
模型决策用 mock_model_step() 模拟，因此不需要 API Key；
搜索工具会真实访问维基百科。把 mock 换成模型 API 即可接上真实 LLM。
"""

from __future__ import annotations

import argparse
import json
from typing import Any

from search_tool import TOOL_SPECS, dispatch_tool


DEFAULT_QUESTION = "什么是检索增强生成（RAG）？"
MAX_STEPS = 3


def make_search_query(question: str) -> str:
    """把问句收成更短的搜索词。真实模型通常也会自己改写查询。"""
    text = question.strip()
    for prefix in ("请问", "请介绍", "介绍一下", "解释一下", "什么是"):
        if text.startswith(prefix):
            text = text[len(prefix) :]
            break
    return text.strip("？?。 ，,") or question


def mock_model_step(question: str, observations: list[dict[str, Any]]) -> dict[str, Any]:
    """
    模拟模型在每一步的决策。

    真实接入时，把 question、TOOL_SPECS 和已有 observations 发给模型，
    让它返回下面两种结构之一：
      {"type": "action", "thought": "...", "tool_name": "web_search", "arguments": {...}}
      {"type": "finish", "thought": "...", "answer": "..."}
    """
    # TODO：接入模型时，在这里发送 messages + TOOL_SPECS。
    if not observations:
        return {
            "type": "action",
            "thought": "这个问题需要外部资料，不能只靠记忆回答。先把问句收成关键词再搜索。",
            "tool_name": "web_search",
            "arguments": {"query": make_search_query(question), "limit": 3},
        }

    last = observations[-1]
    if not last.get("ok"):
        return {
            "type": "finish",
            "thought": "搜索失败，应该如实说明，而不是编造内容。",
            "answer": f"我尝试联网搜索，但没有拿到结果：{last.get('error')}。",
        }

    results = last.get("results") or []
    if not results:
        return {
            "type": "finish",
            "thought": "接口通了，但没有相关条目。",
            "answer": f"网上没有搜到与「{last.get('query', question)}」直接对应的公开条目。",
        }

    lines = [f"根据联网搜索，「{question}」可以这样理解：", ""]
    for index, item in enumerate(results, start=1):
        lines.append(f"{index}. {item['title']}：{item['snippet']}")
        lines.append(f"   来源：{item['url']}")
    lines.append("")
    lines.append("以上内容来自本次搜索结果，不是模型凭空生成的。")
    return {
        "type": "finish",
        "thought": "已经拿到带出处的摘要，可以据此整理回答。",
        "answer": "\n".join(lines),
    }


def run_agent(question: str, max_steps: int = MAX_STEPS) -> dict[str, Any]:
    """跑一轮 ReAct：最多 max_steps 次工具调用，然后必须给出最终回答。"""
    print("=== 提供给模型的工具 ===")
    for tool in TOOL_SPECS:
        print(f"- {tool['name']}: {tool['description']}")
        print(f"  参数：{tool['parameters']}")

    print(f"\n=== 用户问题 ===\n{question}")

    observations: list[dict[str, Any]] = []
    trace: list[dict[str, Any]] = []

    for step in range(1, max_steps + 1):
        decision = mock_model_step(question, observations)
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
        observations.append(result)
        trace.append({"step": step, "decision": decision, "observation": result})

        print("观察：")
        print(json.dumps(result, ensure_ascii=False, indent=2))

    fallback = "已达到最大步数，仍未形成最终回答。"
    print("\n=== 最终回答 ===")
    print(fallback)
    return {"question": question, "answer": fallback, "trace": trace}


def main() -> None:
    parser = argparse.ArgumentParser(description="带联网搜索的简易教学 Agent")
    parser.add_argument("question", nargs="?", default=DEFAULT_QUESTION, help="要问的问题")
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    args = parser.parse_args()
    run_agent(args.question, max_steps=args.max_steps)


if __name__ == "__main__":
    main()
