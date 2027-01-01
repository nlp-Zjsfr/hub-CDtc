# -*- coding: utf-8 -*-
"""离线演示：用「假模型」跑一遍，看清楚子代理机制本身（不需要 Key、不联网）。

假模型按固定剧本回复，所以这里证明的是 Harness 的行为（并行、不阻塞、只回结论、只一层），
不是模型会不会做出这样的决定。

  python demo.py
"""
import json
import sys
import time

from harness.agent import ReActAgent, Tracer
from harness.llm import Reply, ToolCall
from harness.subagents import SubAgentManager
from harness.toolbox import Tool, Toolbox, make_result
from tools import basic

CITIES = ["北京", "上海", "广州"]
SEARCH_SECONDS = 1.0


def slow_search(query):
    time.sleep(SEARCH_SECONDS)      # 假装是一次很慢的联网搜索
    return make_result(True, f"【假搜索结果】{query}：头条一、头条二、头条三（原始材料很长……）")


class ScriptedLLM:
    """按对话内容决定下一步。主代理和子代理共用，所以不能用全局计数器（线程会互相干扰）。"""

    def __call__(self, messages, tools):
        if "子代理，只完成" in messages[0]["content"]:
            return self._child(messages)
        return self._parent(messages)

    def _child(self, messages):
        city = messages[1]["content"][:2]
        if messages[-1]["role"] != "tool":
            return Reply("", [ToolCall("c1", "slow_search", json.dumps({"query": city + " 新闻"}, ensure_ascii=False))])
        return Reply(f"{city}：三条要点（结论版）。")

    def _parent(self, messages):
        rounds = 0
        for m in messages:
            if m.get("tool_calls"):
                rounds += 1
        if rounds == 0:
            calls = []
            for i in range(len(CITIES)):
                task = CITIES[i] + "最近三天的新闻，总结三条"
                calls.append(ToolCall(f"p{i}", "spawn_agent", json.dumps({"task": task}, ensure_ascii=False)))
            return Reply("三件事互不依赖，分给三个子代理。", calls)
        if rounds == 1:
            # 子代理还在跑，主代理先做别的事 —— 这就是「不阻塞」
            return Reply("", [ToolCall("p3", "calculate", '{"expression": "3*3"}'),
                              ToolCall("p4", "list_agents", "{}")])
        if rounds == 2:
            return Reply("", [ToolCall("p5", "wait_agent", "{}")])
        return Reply("汇总：北京、上海、广州各三条要点已收齐，共 9 条。")


def build_demo_toolbox():
    box = Toolbox()
    box.add(Tool("slow_search", "搜索（演示用的假工具）", {"query": {"type": "string"}}, ["query"], slow_search))
    box.add(Tool("calculate", "算术", {"expression": {"type": "string"}}, ["expression"], basic.calculate))
    return box


def run_demo(sink=print):
    llm = ScriptedLLM()
    tracer = Tracer(sink)
    manager = SubAgentManager(llm, build_demo_toolbox(), tracer=tracer)
    parent = ReActAgent("main", llm, manager.parent_toolbox(), "你是主代理。", max_steps=12,
                        tracer=tracer, inbox=manager)
    try:
        result = parent.run("分别总结北京、上海、广州最近三天的新闻。")
    finally:
        manager.cancel_all()
    return result, manager, tracer


def main():
    result, manager, _ = run_demo()
    print("\n最终回答：" + result.answer)
    child_total = 0.0
    for agent_id in manager.tasks:
        child_total += manager.tasks[agent_id].seconds
    print(f"整体耗时 {result.seconds:.1f}s；三个子代理耗时相加 {child_total:.1f}s（串行大约要这么久）")
    print("\n主代理对话里出现过子代理的原始搜索材料吗？",
          "出现过" if "原始材料" in json.dumps(result.messages, ensure_ascii=False) else "没有，只有结论")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
