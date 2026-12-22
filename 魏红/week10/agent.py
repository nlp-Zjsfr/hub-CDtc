# -*- coding: utf-8 -*-
"""联网搜索 Agent：ReAct 循环（问模型 → 有工具调用就执行并回填 → 再问；没有工具调用就是最终答案）。

安全阀：步数上限；同一调用（工具+参数）连续失败/重复 3 次直接拦下；步数用完后强制收尾（不给工具）。
LLM 走 OpenAI 兼容接口：LLM_API_KEY / LLM_BASE_URL / LLM_MODEL。"""
import json
import os
import time
from datetime import datetime

from tools import registry

SYSTEM = """你是一个能联网搜索的研究助手。今天是 {today}（星期{weekday}）。
原则：
1. 最近发生的事、你不确定的事实，必须先用 web_search，不凭记忆回答。
2. 多跳问题（A 的 B 的 C）一次只搜一条边：用上一次搜到的结果构造下一次查询。
3. 摘要不够确凿时用 fetch_page 打开原文核对数字和日期。
4. 算数一律用 calculate。
5. 搜不到就说搜不到，不要编造；相互矛盾的来源要指出。
6. 回答末尾列出引用的来源 URL。最多可调用 {max_steps} 次工具，尽量少。"""


class Step:
    def __init__(self, no, tool, args, observation, ok, ms):
        self.no, self.tool, self.args, self.observation, self.ok, self.ms = no, tool, args, observation, ok, ms


class Agent:
    def __init__(self, llm_chat=None, max_steps=8, emit=print):
        self.llm_chat = llm_chat or self._real_chat
        self.max_steps = max_steps
        self.emit = emit
        self.steps = []

    @staticmethod
    def _real_chat(messages, tools):
        from openai import OpenAI
        key = os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
        if not key:
            raise RuntimeError("未配置 LLM_API_KEY（或 DEEPSEEK_API_KEY）")
        client = OpenAI(api_key=key, base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com"))
        kwargs = {"model": os.getenv("LLM_MODEL", "deepseek-chat"), "messages": messages, "temperature": 0}
        if tools:
            kwargs["tools"] = tools
        return client.chat.completions.create(**kwargs).choices[0].message

    def run(self, question):
        now = datetime.now()
        messages = [{"role": "system", "content": SYSTEM.format(today=now.strftime("%Y-%m-%d"), weekday="一二三四五六日"[now.weekday()], max_steps=self.max_steps)},
                    {"role": "user", "content": question}]
        seen = {}
        while len(self.steps) < self.max_steps:
            msg = self.llm_chat(messages, registry.TOOL_SPECS)
            calls = getattr(msg, "tool_calls", None)
            if not calls:
                return (msg.content or "").strip()
            messages.append({"role": "assistant", "content": msg.content or "", "tool_calls": [
                {"id": c.id, "type": "function", "function": {"name": c.function.name, "arguments": c.function.arguments}} for c in calls]})
            for c in calls:
                name = c.function.name
                try:
                    args = json.loads(c.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                key = name + json.dumps(args, sort_keys=True, ensure_ascii=False)
                seen[key] = seen.get(key, 0) + 1
                if seen[key] > 2:
                    res = {"ok": False, "content": "【已拦截】同一调用重复多次，请换关键词或换工具，或直接基于已有信息回答。", "error_type": "repeat", "latency_ms": 0}
                else:
                    res = registry.dispatch(name, args)
                step = Step(len(self.steps) + 1, name, args, res["content"], res["ok"], res["latency_ms"])
                self.steps.append(step)
                self.emit(f"  第{step.no}步 {name} {args}  [{'OK' if res['ok'] else 'ERR'} {res['latency_ms']}ms]")
                messages.append({"role": "tool", "tool_call_id": c.id, "content": res["content"]})
        messages.append({"role": "user", "content": "工具调用次数已用完。请仅根据已有信息回答，拿不到的部分明确说拿不到，并列出来源。"})
        return (self.llm_chat(messages, None).content or "").strip()


if __name__ == "__main__":
    import sys
    agent = Agent()
    print(agent.run(" ".join(sys.argv[1:]) or "最近两三天 AI 圈有什么大新闻？"))
