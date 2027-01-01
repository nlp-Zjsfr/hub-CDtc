# -*- coding: utf-8 -*-
"""工具箱：一个代理「手里有什么工具」就是一个 Toolbox 对象。

主代理和子代理的区别只在工具箱里装了什么，循环代码完全一样。
"""
import time


def make_result(ok, content, error_type=None, started=None):
    """所有工具统一的返回形状。失败也是一条结果，交回模型，不打断循环。"""
    latency = 0
    if started is not None:
        latency = int((time.perf_counter() - started) * 1000)
    return {"ok": ok, "content": content, "error_type": error_type, "latency_ms": latency}


class Tool:
    def __init__(self, name, description, properties, required, impl, repeat_guard=True):
        self.name = name
        self.description = description
        self.properties = properties
        self.required = required
        self.impl = impl
        # wait_agent / list_agents 本来就要反复用同样的参数调，不能当成「原地打转」拦掉
        self.repeat_guard = repeat_guard

    def spec(self):
        return {"type": "function", "function": {
            "name": self.name,
            "description": self.description,
            "parameters": {"type": "object", "properties": self.properties, "required": self.required}}}


class Toolbox:
    def __init__(self):
        self._tools = {}

    def add(self, tool):
        self._tools[tool.name] = tool

    def copy(self):
        box = Toolbox()
        for name in self._tools:
            box.add(self._tools[name])
        return box

    def names(self):
        result = []
        for name in self._tools:
            result.append(name)
        return result

    def specs(self):
        result = []
        for name in self._tools:
            result.append(self._tools[name].spec())
        return result

    def is_repeat_guarded(self, name):
        tool = self._tools.get(name)
        return tool is None or tool.repeat_guard

    def dispatch(self, name, args):
        """永不抛异常。工具箱里没有的名字一律当「不存在」——子代理派子代理就是被这里挡住的。"""
        tool = self._tools.get(name)
        if tool is None:
            return make_result(False, f"没有名为 {name} 的工具。可用工具：{', '.join(self.names())}", "not_found")
        try:
            return tool.impl(**args)
        except TypeError as e:
            return make_result(False, f"【参数错误】参数不匹配：{e}", "param_error")
        except Exception as e:
            return make_result(False, f"【工具异常】{type(e).__name__}: {e}", "exec_error")
