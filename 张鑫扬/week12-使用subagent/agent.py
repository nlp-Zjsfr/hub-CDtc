"""
联网搜索 Agent。

主循环就是 Agent 与「直接调接口」的区别：
    问模型 → 模型要搜什么(tool_calls) → 执行搜索 → 结果喂回模型 → 再问
    直到模型不再要工具、直接给出答案。

工具只有一个 web_search：搜索这件事交给模型自己决定搜几次。
"""

import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

import llm
from search import SearchError, format_for_model, search
from skills import registry as skill_registry

SYSTEM_PROMPT = """你是一个联网搜索助手，可以调用 web_search 工具查询互联网。

规则：
1. 涉及事实、数字、日期、新闻时，必须调用 web_search 查证，不要凭记忆回答。
2. 一次只搜一件事。复杂问题拆成多步，后一步可以用前一步搜到的信息。
3. 关键结论尽量有两个来源支撑。搜索没结果就换个说法再试，不要原样重试。
4. 工具失败时会返回错误信息，那是正常情况，换关键词继续，不要当成结论。
5. 最终用中文回答，并列出参考过的 URL。资料里没有的就明说没有，不要编造。

{skill_index}"""


def _matched_skills(question: str) -> list[str]:
    """只取命中的技能名，用于事件推送（前端展示「本次用了哪个技能」）。"""
    return skill_registry.match(question)


WEB_SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": "搜索互联网，返回网页标题、URL、摘要和发布日期。"
                       "一次只搜一个具体的事（一个实体 + 一个属性），不要用长句。",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string",
                          "description": "搜索关键词，不超过 128 字符"},
                "count": {"type": "integer",
                          "description": "返回条数，1~10，默认 5"},
            },
            "required": ["query"],
        },
    },
}

SUBAGENT_TOOL = {
    "type": "function",
    "function": {
        "name": "subagent",
        "description": "派生一个只带 web_search 的搜索子助手完成一项独立子任务，返回它的结论和来源。"
                       "适合把复杂问题拆成多个独立子问题分别调研。",
        "parameters": {
            "type": "object",
            "properties": {
                "task": {"type": "string",
                         "description": "交给子助手的独立调研任务，写清楚要查什么"},
            },
            "required": ["task"],
        },
    },
}

TOOLS = [WEB_SEARCH_TOOL, SUBAGENT_TOOL]

SUBAGENT_SYSTEM_PROMPT = """你是一个搜索子助手，只能调用 web_search 工具查询互联网。

规则：
1. 只围绕交给你的子任务搜索，不要扩展到无关话题。
2. 涉及事实、数字、日期、新闻时，必须调用 web_search 查证，不要凭记忆回答。
3. 一次只搜一件事，关键结论尽量有两个来源支撑。
4. 工具失败时换关键词继续，不要把错误当成结论。
5. 最终用中文给出简洁结论，并列出参考过的 URL。资料里没有的就明说没有，不要编造。"""

MAX_SUBAGENT_STEPS = 4

Emit = Callable[[dict], None]

_URL_RE = re.compile(r"https?://[^\s\)\]，。；\"']+")


def _noop(_event: dict) -> None:
    pass


def _collect_sources(steps: list[dict]) -> list[str]:
    """从观察文本里抽出实际搜到的 URL，便于核对答案里的引用是不是编的。"""
    seen: list[str] = []
    for s in steps:
        for url in _URL_RE.findall(s.get("observation") or ""):
            if url not in seen:
                seen.append(url)
    return seen


def _parse_args(raw: str) -> tuple[dict, str]:
    """模型偶尔输出不合法 JSON，解析失败作为观察结果回传，让它自己改。"""
    try:
        return json.loads(raw or "{}"), ""
    except json.JSONDecodeError:
        return {}, "参数不是合法 JSON，请重新给出一个合法的 JSON 对象。"


class _SearchCache:
    """线程安全的结果缓存：并发的 subagent 会同时读写同一个缓存。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._data: dict[str, str] = {}

    def get(self, key: str) -> str | None:
        with self._lock:
            return self._data.get(key)

    def put(self, key: str, value: str) -> None:
        with self._lock:
            self._data[key] = value


def _exec_tool(name: str, args: dict, cache: _SearchCache, emit: Emit,
               call_id: str) -> str:
    """执行一次工具调用。call_id 作为子助手轨迹的父节点。"""
    if name == "web_search":
        return _exec_web_search(args, cache)
    if name == "subagent":
        task = str(args.get("task") or "").strip()
        if not task:
            return "缺少 task 参数，请说明要交给子助手的具体任务。"
        return _run_subagent(task, cache, emit, parent_call_id=call_id)
    return f"没有名为 {name} 的工具，可用工具只有 web_search、subagent。"


def _exec_web_search(args: dict, cache: _SearchCache) -> str:
    """执行一次搜索。相同请求走缓存：重复搜同一句既浪费钱也占上下文。"""
    query = str(args.get("query") or "").strip()
    count = int(args.get("count") or 5)
    key = f"{query}|{count}"
    cached = cache.get(key)
    if cached is not None:
        return cached + "\n\n（这个搜索已执行过，直接复用上次结果。）"

    try:
        results = search(query, count=count)
    except (SearchError, ValueError, TypeError) as e:
        return f"搜索失败：{e}\n请换一个关键词再试。"

    text = format_for_model(query, results)
    cache.put(key, text)
    return text


def _exec_subagent_call(call, step_no: int, cache: _SearchCache,
                        emit: Emit, parent_call_id: str) -> str:
    """执行子助手内部的一次工具调用，并带 parent_call_id 推送轨迹事件。"""
    name = call.function.name
    args, parse_err = _parse_args(call.function.arguments)
    emit({"type": "tool_start", "step": step_no, "tool": name, "args": args,
          "call_id": call.id, "parent_call_id": parent_call_id})
    if parse_err:
        observation = parse_err
    elif name == "web_search":
        observation = _exec_web_search(args, cache)
    else:  # 子助手只允许 web_search，防止递归派生
        observation = f"没有名为 {name} 的工具，可用工具只有 web_search。"
    emit({"type": "step", "step": {"step": step_no, "tool": name, "args": args,
                                   "observation": observation, "call_id": call.id,
                                   "parent_call_id": parent_call_id}})
    return observation


def _run_subagent(task: str, cache: _SearchCache, emit: Emit,
                  parent_call_id: str) -> str:
    """子助手只带 web_search 工具独立跑一轮循环，返回结论文本。"""
    messages = [{"role": "system", "content": SUBAGENT_SYSTEM_PROMPT},
                {"role": "user", "content": task}]
    for step_no in range(1, MAX_SUBAGENT_STEPS + 1):
        msg, _usage = llm.chat(messages, tools=[WEB_SEARCH_TOOL])
        calls = getattr(msg, "tool_calls", None) or []
        if not calls:
            return (msg.content or "").strip()
        messages.append(_assistant_message(msg, calls))
        for call in calls:
            observation = _exec_subagent_call(call, step_no, cache, emit, parent_call_id)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": observation})

    messages.append({"role": "user", "content":
                     "搜索次数已用完。请只用上面已搜到的信息给出结论并列出 URL，不要编造。"})
    msg, _usage = llm.chat(messages, tools=None)
    return (msg.content or "").strip()


def _assistant_message(msg, calls: list) -> dict:
    """assistant 消息必须连同 tool_calls 一起回填，否则下一轮请求会报格式错误。"""
    return {
        "role": "assistant",
        "content": msg.content or "",
        "tool_calls": [
            {"id": c.id, "type": "function",
             "function": {"name": c.function.name, "arguments": c.function.arguments}}
            for c in calls
        ],
    }


class SearchAgent:
    """最小可用的联网搜索 Agent：模型决策 + 代码执行 + 事件推送。"""

    def __init__(self, max_steps: int = 6):
        self.max_steps = max_steps

    def run(self, question: str, emit: Emit | None = None) -> dict:
        emit = emit or _noop
        messages = [{"role": "system", "content": self._system(question)},
                    {"role": "user", "content": question}]
        steps: list[dict] = []
        cache = _SearchCache()
        emit({"type": "start", "question": question, "tools": ["web_search", "subagent"],
              "skills": _matched_skills(question)})

        for step_no in range(1, self.max_steps + 1):
            msg, _usage = llm.chat(messages, tools=TOOLS)
            calls = getattr(msg, "tool_calls", None) or []

            if not calls:  # 模型不再要工具 = 可以收尾了
                return self._finish(msg.content, steps, emit)

            messages.append(_assistant_message(msg, calls))
            records = self._run_calls(calls, step_no, cache, emit)
            for call, record in zip(calls, records):
                messages.append({"role": "tool", "tool_call_id": call.id,
                                 "content": record["observation"]})
            steps.extend(records)

        return self._force_finish(messages, steps, emit)

    @staticmethod
    def _system(question: str) -> str:
        """按需拼 system prompt：索引层常驻，命中的技能正文才展开。"""
        _names, body = skill_registry.resolve(question)
        text = SYSTEM_PROMPT.format(skill_index=skill_registry.index_block())
        return text + ("\n\n" + body if body else "")

    def _run_calls(self, calls: list, step_no: int, cache: _SearchCache,
                   emit: Emit) -> list[dict]:
        """同一轮多个 tool_call 并发执行（全是 I/O 等待），结果按原顺序返回。"""
        for call in calls:
            args, _ = _parse_args(call.function.arguments)
            emit({"type": "tool_start", "step": step_no, "tool": call.function.name,
                  "args": args, "call_id": call.id, "parent_call_id": None})
        if len(calls) == 1:
            return [self._execute_call(calls[0], step_no, cache, emit)]
        with ThreadPoolExecutor(max_workers=len(calls)) as pool:
            return list(pool.map(
                lambda call: self._execute_call(call, step_no, cache, emit), calls))

    @staticmethod
    def _execute_call(call, step_no: int, cache: _SearchCache, emit: Emit) -> dict:
        """执行单个 tool_call，发出 step 事件（线程安全：emit 由调用方保证）。"""
        name = call.function.name
        args, parse_err = _parse_args(call.function.arguments)
        observation = parse_err or _exec_tool(name, args, cache, emit, call.id)
        record = {"step": step_no, "tool": name, "args": args,
                  "observation": observation, "call_id": call.id, "parent_call_id": None}
        emit({"type": "step", "step": record})
        return record

    def _force_finish(self, messages: list, steps: list, emit: Emit) -> dict:
        """步数用尽：再问一次但不给工具，让它用已有信息作答，不要空手而归。"""
        messages.append({"role": "user", "content":
                         "搜索次数已用完。请只用上面已搜到的信息回答，"
                         "并说明还缺哪些信息、为什么没拿到。不要编造。"})
        msg, _usage = llm.chat(messages, tools=None)
        return self._finish(msg.content, steps, emit)

    @staticmethod
    def _finish(answer: str, steps: list, emit: Emit) -> dict:
        answer = (answer or "").strip()
        sources = _collect_sources(steps)
        emit({"type": "final", "answer": answer, "steps": steps, "sources": sources})
        return {"answer": answer, "steps": steps, "sources": sources}
