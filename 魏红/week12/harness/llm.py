# -*- coding: utf-8 -*-
"""模型接口。循环只认 Reply / ToolCall 两个小对象，所以换成假模型就能离线测。

真模型走 OpenAI 兼容接口，配置全部来自环境变量，代码里不放任何 Key：
  LLM_API_KEY（或 DEEPSEEK_API_KEY）、LLM_BASE_URL、LLM_MODEL
"""
import os


class ToolCall:
    def __init__(self, call_id, name, arguments):
        self.id = call_id
        self.name = name
        self.arguments = arguments      # JSON 字符串，和接口返回的一样


class Reply:
    def __init__(self, content="", tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls or []


class OpenAICompatibleLLM:
    def __init__(self):
        key = os.getenv("LLM_API_KEY") or os.getenv("DEEPSEEK_API_KEY")
        if not key:
            raise RuntimeError("未配置 LLM_API_KEY（或 DEEPSEEK_API_KEY）。没有 Key 可以先跑 python demo.py")
        from openai import OpenAI
        self.client = OpenAI(api_key=key, base_url=os.getenv("LLM_BASE_URL", "https://api.deepseek.com"),
                             timeout=120)
        self.model = os.getenv("LLM_MODEL", "deepseek-chat")

    def __call__(self, messages, tools):
        kwargs = {"model": self.model, "messages": messages, "temperature": 0}
        if tools:
            kwargs["tools"] = tools
        message = self.client.chat.completions.create(**kwargs).choices[0].message
        calls = []
        for c in message.tool_calls or []:
            calls.append(ToolCall(c.id, c.function.name, c.function.arguments))
        return Reply(message.content or "", calls)
