# -*- coding: utf-8 -*-
"""
离线自检（不联网、不需要 API Key）。
A 部分：直接调两个工具，检查正常/边界/恶意输入。
B 部分：用"假模型"驱动真实的 ReAct 循环，检查工具能被循环正确调用。
运行：python selfcheck.py
"""
import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import llm_client          # noqa: E402
from harness import react              # noqa: E402
from tools import registry             # noqa: E402

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + name + (f"  {detail}" if detail else ""))


def part_a():
    call = registry.dispatch
    r = call("calculate", {"expression": "1480*300*1.005"})
    check("计算：乘法", r["ok"] and "446220" in r["content"] and "446219.99999999994" in r["content"])
    r = call("calculate", {"expression": "round(0.811*100, 1)"})
    check("计算：round", r["ok"] and "81.1" in r["content"])
    r = call("calculate", {"expression": "sqrt(16)+abs(-3)+max(1,2)"})
    check("计算：白名单函数", r["ok"] and "= 9" in r["content"])
    r = call("calculate", {"expression": "1/0"})
    check("计算：除零", (not r["ok"]) and "除数为 0" in r["content"])
    r = call("calculate", {"expression": "__import__('os').system('echo hi')"})
    check("计算：拒绝注入", not r["ok"])
    r = call("calculate", {"expression": "9**9**9"})
    check("计算：指数爆炸被拦", not r["ok"])
    r = call("calculate", {"expression": "x+1"})
    check("计算：拒绝变量", not r["ok"])
    r = call("calculate", {"expression": "5%"})
    check("计算：5% 给出改写提示", (not r["ok"]) and "小数" in r["content"])
    r = call("calculate", {"expression": ""})
    check("计算：空表达式", not r["ok"])

    for text, want in [("El Banco Central elevó las tasas de interés.", "es"),
                       ("今日は東京で株価が上がりました", "ja"),
                       ("央行今天宣布调整利率", "zh"),
                       ("The central bank raised interest rates today.", "en")]:
        r = call("detect_language", {"text": text})
        got = r["data"]["lang"] if r["ok"] else None
        check(f"语种：{want}", got == want, f"得到 {got}")
    r = call("detect_language", {"text": "ab"})
    check("语种：过短", not r["ok"])
    r = call("detect_language", {"text": "12345 !!!"})
    check("语种：无字母", not r["ok"])
    r = call("no_such_tool", {})
    check("注册表：未知工具", not r["ok"])
    r = call("calculate", {"wrong": 1})
    check("注册表：参数名错误不抛异常", not r["ok"])
    names = registry.TOOL_NAMES
    check("注册表：schema 与实现一一对应", set(names) == set(registry.TOOL_IMPLS) and "calculate" in names and "detect_language" in names)


class FakeLLM:
    """按脚本依次返回：先调语种，再用观察里的置信度调计算器，最后给答案。"""

    def __init__(self):
        self.turn = 0

    def chat(self, messages, tools=None):
        self.turn += 1

        def call(i, name, args):
            fn = SimpleNamespace(name=name, arguments=json.dumps(args, ensure_ascii=False))
            return SimpleNamespace(id=f"c{i}", function=fn)

        if self.turn == 1:
            msg = SimpleNamespace(content="先判语种", tool_calls=[call(1, "detect_language", {"text": "El Banco Central elevó las tasas de interés."})])
        elif self.turn == 2:
            obs = messages[-1]["content"]
            conf = obs.split("置信度 ")[1].split("）")[0]
            msg = SimpleNamespace(content="再算", tool_calls=[call(2, "calculate", {"expression": f"round({conf}*100, 1)"})])
        else:
            msg = SimpleNamespace(content="语种是 es，置信度换算成百分数见上。", tool_calls=None)
        return msg, 0


def part_b():
    fake = FakeLLM()
    original = llm_client.chat
    llm_client.chat = fake.chat
    try:
        from modes.function_call.runner import run
        traj = asyncio.run(run("先判断语种再把置信度乘 100"))
    finally:
        llm_client.chat = original
    steps = traj.steps
    check("循环：2 步", len(steps) == 2)
    check("循环：工具顺序", [s.tool for s in steps] == ["detect_language", "calculate"])
    check("循环：每步 ok", all(s.ok for s in steps))
    check("循环：参数来自上一步观察", steps[1].args["expression"].startswith("round(0."))
    check("循环：有最终答案", bool(traj.final_answer))


if __name__ == "__main__":
    part_a()
    part_b()
    print(f"\n{sum(RESULTS)} / {len(RESULTS)} 项通过")
    raise SystemExit(0 if all(RESULTS) else 1)
