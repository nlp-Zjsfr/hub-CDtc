# -*- coding: utf-8 -*-
"""ReAct 循环。主代理和子代理用的是同一个类。

两处和上一版（week10）不同：
  1. inbox：主代理多一个「收件箱」（子代理管理器）。子代理做完的结果会在下一次问模型前塞进对话；
     模型想收尾但还有子代理没交差时，循环先等它们，不让结果悄悄丢掉。子代理没有 inbox。
  2. cancel：每一步之间检查一次取消标记。
"""
import json
import threading
import time

MAX_REPEAT = 2


class AgentResult:
    def __init__(self, status, answer, steps, seconds, messages):
        self.status = status          # done / step_limit / cancelled / failed
        self.answer = answer
        self.steps = steps
        self.seconds = seconds
        self.messages = messages


class Tracer:
    """多个线程一起打印，加锁免得串行。每行带相对时间，能看出谁和谁在同时跑。"""

    def __init__(self, sink=print):
        self.sink = sink
        self.started = time.perf_counter()
        self.lines = []
        self._lock = threading.Lock()

    def log(self, who, text):
        with self._lock:
            line = f"[+{time.perf_counter() - self.started:5.1f}s] {who:6s} {text}"
            self.lines.append(line)
            if self.sink:
                self.sink(line)


class ReActAgent:
    def __init__(self, name, llm, toolbox, system_prompt, max_steps=8, tracer=None,
                 cancel_event=None, inbox=None):
        self.name = name
        self.llm = llm
        self.toolbox = toolbox
        self.system_prompt = system_prompt
        self.max_steps = max_steps
        self.tracer = tracer or Tracer(None)
        self.cancel_event = cancel_event or threading.Event()
        self.inbox = inbox
        self.steps = 0

    def run(self, task):
        started = time.perf_counter()
        messages = [{"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": task}]
        try:
            status, answer = self._loop(messages)
        except Exception as e:
            status, answer = "failed", f"{type(e).__name__}: {e}"
        return AgentResult(status, answer, self.steps, time.perf_counter() - started, messages)

    def _loop(self, messages):
        seen = {}
        while self.steps < self.max_steps:
            if self.cancel_event.is_set():
                return "cancelled", "（已取消）"
            if self.inbox is not None:
                notice = self.inbox.collect_finished()
                if notice:
                    messages.append({"role": "user", "content": notice})

            reply = self.llm(messages, self.toolbox.specs())
            # 问模型这几秒里可能被取消了：取消之后不要再执行工具
            if self.cancel_event.is_set():
                return "cancelled", "（已取消）"

            if not reply.tool_calls:
                if self.inbox is not None and self.inbox.has_unreported():
                    self.tracer.log(self.name, "想收尾，但还有子代理结果没收，先等齐")
                    messages.append({"role": "assistant", "content": reply.content or "（等待子代理）"})
                    messages.append({"role": "user", "content": self.inbox.wait_all()
                                     + "\n请结合上面的子代理结果给出最终回答。"})
                    continue
                messages.append({"role": "assistant", "content": reply.content})
                return "done", reply.content.strip()

            self._run_tools(reply, messages, seen)

        return "step_limit", self._forced_summary(messages)

    def _run_tools(self, reply, messages, seen):
        calls = []
        for c in reply.tool_calls:
            calls.append({"id": c.id, "type": "function",
                          "function": {"name": c.name, "arguments": c.arguments}})
        messages.append({"role": "assistant", "content": reply.content or "", "tool_calls": calls})

        # 一条回复里的每个调用都必须配一条 tool 消息，所以整批做完再看步数
        for c in reply.tool_calls:
            self.steps += 1
            try:
                args = json.loads(c.arguments or "{}")
                if not isinstance(args, dict):
                    raise ValueError("参数必须是 JSON 对象")
                problem = ""
            except ValueError as e:
                args, problem = {}, f"【参数错误】arguments 不是合法的 JSON 对象：{e}"

            key = c.name + (c.arguments or "")
            seen[key] = seen.get(key, 0) + 1
            if problem:
                content = problem
            elif seen[key] > MAX_REPEAT and self.toolbox.is_repeat_guarded(c.name):
                content = "【已拦截】同一调用重复多次。请换参数、换工具，或基于已有信息回答。"
            else:
                self.tracer.log(self.name, f"第{self.steps}步 {c.name} {_short(c.arguments)}")
                content = self.toolbox.dispatch(c.name, args)["content"]
            messages.append({"role": "tool", "tool_call_id": c.id, "content": content})

    def _forced_summary(self, messages):
        notice = ""
        if self.inbox is not None and self.inbox.has_unreported():
            notice = self.inbox.wait_all() + "\n"
        messages.append({"role": "user", "content": notice + "工具调用次数已用完。请仅根据已有信息回答，"
                                                           "拿不到的部分明确说拿不到。"})
        answer = self.llm(messages, None).content.strip()
        messages.append({"role": "assistant", "content": answer})
        return answer


def _short(text, limit=70):
    text = (text or "").replace("\n", " ")
    return text if len(text) <= limit else text[:limit] + "…"
