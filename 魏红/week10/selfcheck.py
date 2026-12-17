# -*- coding: utf-8 -*-
"""自检：工具（含真实联网搜索）+ 用假模型驱动真实循环验证多跳。无需 LLM Key。"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent import Agent            # noqa: E402
from tools import registry         # noqa: E402

R = []


def check(name, ok, detail=""):
    R.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + name + (f"  {detail}" if detail else ""))


def call(i, name, args):
    return SimpleNamespace(id=f"c{i}", function=SimpleNamespace(name=name, arguments=json.dumps(args, ensure_ascii=False)))


class Script:
    """多跳脚本：先搜 A，再用搜到的 URL 读原文，再算数，最后回答。"""

    def __init__(self):
        self.turn = 0
        self.seen_obs = []

    def __call__(self, messages, tools):
        self.turn += 1
        if messages[-1]["role"] == "tool":
            self.seen_obs.append(messages[-1]["content"])
        if self.turn == 1:
            return SimpleNamespace(content="", tool_calls=[call(1, "get_current_time", {})])
        if self.turn == 2:
            return SimpleNamespace(content="", tool_calls=[call(2, "web_search", {"query": "DeepSeek 最新发布 2026"})])
        if self.turn == 3:
            url = self.seen_obs[-1].split("\n")[2].strip()      # 取第一条结果的 URL
            return SimpleNamespace(content="", tool_calls=[call(3, "fetch_page", {"url": url})])
        if self.turn == 4:
            return SimpleNamespace(content="", tool_calls=[call(4, "calculate", {"expression": "(1230-1100)/1100*100"})])
        return SimpleNamespace(content="已核对。来源见上。", tool_calls=None)


def main():
    r = registry.dispatch("calculate", {"expression": "round(1480*300*1.005, 2)"})
    check("计算器", r["ok"] and "446220" in r["content"])
    check("计算器拒绝注入", not registry.dispatch("calculate", {"expression": "__import__('os')"})["ok"])
    check("当前时间", registry.dispatch("get_current_time", {})["ok"])
    check("空查询报参数错误", registry.dispatch("web_search", {"query": ""})["error_type"] == "param_error")
    check("未知工具不抛异常", not registry.dispatch("nope", {})["ok"])
    check("错误参数名不抛异常", not registry.dispatch("calculate", {"x": 1})["ok"])
    check("fetch_page 拒绝非 http", not registry.dispatch("fetch_page", {"url": "file:///etc/passwd"})["ok"])

    s = registry.dispatch("web_search", {"query": "今天 AI 新闻"})
    check("真实联网搜索", s["ok"] and "[1]" in s["content"], s["content"].split("\n")[0][:80])

    script = Script()
    agent = Agent(llm_chat=script, emit=lambda x: None)
    answer = agent.run("DeepSeek 最近发布了什么？")
    check("循环：4 步工具调用", [x.tool for x in agent.steps] == ["get_current_time", "web_search", "fetch_page", "calculate"])
    check("循环：fetch_page 用的是搜索结果里的 URL", agent.steps[2].args["url"].startswith("http") and agent.steps[2].args["url"] in agent.steps[1].observation)
    check("循环：给出答案", bool(answer))

    # 重复调用拦截
    class Loop:
        def __init__(self): self.n = 0
        def __call__(self, messages, tools):
            self.n += 1
            if tools is None:
                return SimpleNamespace(content="收尾", tool_calls=None)
            return SimpleNamespace(content="", tool_calls=[call(self.n, "calculate", {"expression": "1/0"})])
    a2 = Agent(llm_chat=Loop(), max_steps=5, emit=lambda x: None)
    ans = a2.run("x")
    check("重复失败被拦截", any(x.observation.startswith("【已拦截】") for x in a2.steps))
    check("步数耗尽后强制收尾", ans == "收尾" and len(a2.steps) == 5)
    print(f"\n{sum(R)} / {len(R)} 项通过")
    return 0 if all(R) else 1


if __name__ == "__main__":
    raise SystemExit(main())
