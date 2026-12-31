"""在主代理的工具调用内执行一层独立的只读子代理。"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from concurrent.futures import Executor
from functools import partial
from uuid import uuid4

from openai import APITimeoutError

from common import llm_client
from common.trajectory import SubagentRun, Trajectory, add_usage
from harness.context import ContextManager
from harness.react import ToolProvider, default_system_prompt, run_agent


READ_ONLY_TOOLS = frozenset({"search_report", "query_graph", "read_report_section"})


class ReadOnlyProvider:
    """按白名单过滤 schema 和实际执行，子代理只能读取业务资料。"""

    def __init__(self, provider: ToolProvider):
        self._provider = provider
        self.name = provider.name
        self._tools = [
            spec for spec in provider.openai_tools()
            if spec.get("function", {}).get("name") in READ_ONLY_TOOLS
        ]
        self._allowed = {spec["function"]["name"] for spec in self._tools}

    def openai_tools(self) -> list[dict]:
        return self._tools

    async def call(self, tool_name: str, args: dict) -> dict:
        if tool_name not in self._allowed:
            return {"ok": False, "content": f"子代理无权调用 {tool_name}。",
                    "error_type": "exec_error", "latency_ms": 0}
        return await self._provider.call(tool_name, args)


class SubagentManager:
    def __init__(
        self,
        provider: ToolProvider,
        executor: Executor,
        *,
        prepare: Callable[[str], tuple[str, str]] | None = None,
        make_context: Callable[[], ContextManager] | None = None,
        max_subagents: int = 3,
        max_steps: int = 4,
        timeout: float = 60,
    ):
        self._provider = ReadOnlyProvider(provider)
        self._executor = executor
        self._prepare = prepare
        self._make_context = make_context
        self._max_subagents = max_subagents
        self._max_steps = max_steps
        self._timeout = timeout

    async def delegate(self, args: dict, *, parent: Trajectory, tool_call_id: str) -> dict:
        task = args.get("task")
        background = args.get("context", "")
        if not isinstance(task, str) or not task.strip() or len(task) > 2000:
            return {"ok": False, "content": "task 需要填写子任务，最多 2000 字符。",
                    "error_type": "bad_args", "latency_ms": 0}
        if not isinstance(background, str) or len(background) > 4000:
            return {"ok": False, "content": "context 必须是最多 4000 字符的文本。",
                    "error_type": "bad_args", "latency_ms": 0}
        if len(parent.subagents) >= self._max_subagents:
            return {"ok": False, "content": f"已达到本轮 {self._max_subagents} 个子代理的上限。",
                    "error_type": "exec_error", "latency_ms": 0}

        task = task.strip()
        run = SubagentRun(uuid4().hex, parent.agent_id, tool_call_id, task)
        parent.subagents.append(run)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._timeout
        started = time.perf_counter()

        async def chat(messages, tools):
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise TimeoutError
            request = partial(llm_client.chat, messages, tools=tools, timeout=remaining)
            msg, usage = await loop.run_in_executor(self._executor, request)
            add_usage(run.tokens, usage)
            return msg, usage

        try:
            memory, skills = self._prepare(task) if self._prepare is not None else ("", "")
            cm = self._make_context() if self._make_context is not None else ContextManager(
                budget=24_000, strategy="truncate")
            question = f"{task}\n\n必要背景：\n{background.strip()}" if background.strip() else task
            prompt = default_system_prompt(self._max_steps) + (
                "\n\n你负责一个独立的核查子任务。向主代理简洁汇报查到的结论、可核查的来源"
                "（公司、年份、页码或图谱查询），并列出未查到的部分。"
            )
            run.trajectory = await asyncio.wait_for(
                run_agent(
                    question, self._provider, max_steps=self._max_steps,
                    context=cm, memory_block=memory, skills_index=skills, system_prompt=prompt,
                    agent_id=run.agent_id, parent_agent_id=parent.agent_id, chat=chat,
                ),
                timeout=max(0, deadline - loop.time()),
            )
            if run.trajectory.answer_ok:
                run.status, error_type = "completed", None
                content = run.trajectory.final_answer
                if len(content) > 4000:
                    content = content[:4000] + "\n（子代理结果已截断）"
            else:
                run.status, error_type = "failed", "empty"
                content = "子代理未能给出结果。" + run.trajectory.final_answer
        except (asyncio.TimeoutError, APITimeoutError):
            run.status, error_type = "timeout", "timeout"
            content = f"子代理超时（上限 {self._timeout:g} 秒），当前没有可用结论。"
        except Exception as exc:
            run.status, error_type = "failed", "exec_error"
            content = f"子代理执行失败（{type(exc).__name__}），当前没有可用结论。"
        finally:
            run.latency_ms = int((time.perf_counter() - started) * 1000)

        return {"ok": error_type is None, "content": content, "error_type": error_type,
                "latency_ms": run.latency_ms, "subagent": run.summary()}
