"""Harness：主循环 + 子代理派发。

这个文件要回答的只有一件事：**父代理把活派给子代理，怎么派、怎么收、怎么防失控。**
对应课件「04 · 子代理」的六个问题，逐条落到代码：

  1. 初始上下文  blank：空白对话，只给 task 里那段任务说明；
                 fork ：复制父级已完成的轮次（parent_turns 原样放到子代理 messages 前面）
  2. 生命周期    异步：delegate_task 立刻回执（已启动 tm-xxx），不傻等；
                 结果靠完成通知回灌成父级「新的一轮」（user 消息）；
                 wait_subagent 只在父级明确需要时才阻塞等待
  3. 预算与深度  深度 max_depth（默认 1：子代理不能再派；0 = 禁止派；2 = 允许再派一层）；
                 同时最多 max_concurrent 个；子代理自己 max_steps 步；墙钟 timeout_s 到点收摊
  4. 工具与权限  子代理只拿 tools 列出的工具，且必须是父级可用工具的子集；
                 派发类 / 提问类工具永远禁给；越权请求直接拒绝（只减不增）
  5. 产出        text：一段结论；json：按 output_schema 校验，不合格只补写一遍
  6. 隔离        thread：同进程线程，共用进程内票据板；subprocess：另起解释器进程 +
                 独立工作目录，结果经标准输出 JSON 回来

设计上的一条硬线：**父代理拿到的不是子代理的全部记忆，只是它最后说出口的结论。**
子代理的中间工具结果留在子代理自己的循环里，不进父级上下文——这正是「只回结论」。

结构上只有两个循环函数：
  · run_agent    主/父代理：问模型 → 执行工具或派发 → 收通知 → 再问
  · run_subagent 子代理  ：同一个「问模型 → 调工具 → 回填」的循环，但只能调收窄后的工具；
                            它可以再派子代理（此时它自己的 role 变成派发者），
                            所以「派发」不是只有顶层才有，深度由 max_depth 统一管。
"""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable

import tools as T
from subagent import SubagentRun, SubagentSpec, TicketBoard

Emit = Callable[[dict], None]


def _noop(_event: dict) -> None:
    pass


def _now() -> str:
    return datetime.now().strftime("%H:%M:%S")


# ---------------------------------------------------------------- 策略（防失控的笼子）

@dataclass
class Policy:
    """父级这一侧的限制。改动任一字段都能单独演示一种取舍。"""

    max_depth: int = 1            # 允许的嵌套层数：0=不让派 / 1=只能派一层（子代理不能再派）/ 2=可再派一层
    max_concurrent: int = 4       # 同时最多跑几个子代理（全局）
    max_steps: int = 10           # 主代理最多几步工具调用
    sub_max_steps: int = 4        # 子代理默认步数上限
    sub_timeout_s: float = 60.0   # 子代理默认墙钟超时
    isolation: str = "thread"     # thread | subprocess
    wait_on_exit: bool = True     # 主代理想收尾时若还有子在跑：True = 等它们回来再收尾
    forbidden_for_sub: tuple[str, ...] = (
        "delegate_task", "check_subagent", "wait_subagent", "ask_user",
    )
    # 父级可用的研究工具（子代理只能从这里收窄，不能变多）
    parent_tools: tuple[str, ...] = ("search_report", "lookup_item", "calculate", "query_graph")
    enable_delegation: bool = True   # 关掉 = 对照实验：只有单代理


ROLES: dict[str, str] = {
    "researcher": "你是子代理（角色：研究员）。只做被交代的那一件事：查数、算数、给结论并带出处。",
    "checker": "你是子代理（角色：核对员）。只做被交代的那一件事：复核数字与出处，指出不一致。",
    "writer": "你是子代理（角色：撰稿员）。只做被交代的那一件事：把给定的证据写成简短结论。",
}

PARENT_PROMPT = """你是子代理派发者（主代理），可以自己用工具，也可以把子任务派给子代理。

工作原则：
1. 能一次工具调用就答完的事，自己查，不要派人。
2. 需要并行查多个独立的小问题（如几家公司、几个行项目）时，用 delegate_task 各派一个子代理。
   子代理看不到主对话，所以 task 必须自包含：公司、年份、行项目、交什么格式都写清楚。
3. delegate_task 立刻返回回执（已启动 tm-xxx），不要傻等；子代理完成后结论会作为新的一轮自动送回来。
   只有真的必须先拿到结果才能继续时，才用 wait_subagent。
4. 拿到子代理的结论后，汇总成给用户的回答，保留出处（公司 年份 页码）。
5. 数字必须来自工具或子代理的返回，绝不心算、绝不编造；查不到就如实说查不到。
6. 当前最多允许 {max_steps} 步工具调用。

今天可用：{companies} 的 {years} 年年报切片（本地语料）。"""


def _role_prompt(spec: SubagentSpec, *, depth: int, can_delegate: bool = False) -> str:
    base = ROLES.get(spec.role, ROLES["researcher"])
    fmt = ("只输出 JSON，不要解释。结构：由 output_schema 规定，必须包含 required 里的全部字段。"
           if spec.output_format == "json" else "交回一段简短结论，每条带出处（公司 年份 页码）。")
    # 允许再派的子代理：它同时是「派发者」，patter 里写上派发者标记（真模型靠提示词，离线脚本靠这个标记分流）
    if can_delegate and spec.role == "delegator":
        base = ("你是子代理派发者（同时也是子代理，深度 "
                f"{depth}）：把这个任务再拆成几个独立的小任务派给下一层子代理，"
                "等它们的结论回来后汇总交差。")
    return (
        f"你是子代理（深度 {depth}），只负责下面这一件事，做完就交差：\n"
        f"{spec.task}\n\n"
        f"{base}\n"
        f"交付格式：{fmt}\n"
        f"规则：\n"
        f"1. 只能使用给你的工具；数字必须来自工具返回，绝不心算、绝不编造。\n"
        f"2. 查不到就如实说查不到，不要用记忆补。\n"
        f"3. 最多 {spec.max_steps} 步工具调用，优先用最少步骤完成。\n"
        f"4. 你交回去的是给父代理的一段结论，不是过程流水账。"
    )


# ---------------------------------------------------------------- schema 校验（只做最简单的）

def _check_schema(obj, schema: dict | None) -> str:
    """返回空串 = 通过；否则返回给模型看的错误说明。"""
    if not schema:
        return ""
    if not isinstance(obj, dict):
        return f"顶层必须是 JSON 对象（现在是 {type(obj).__name__}）"
    missing = [k for k in (schema.get("required") or []) if k not in obj]
    if missing:
        return f"缺少必填字段：{', '.join(missing)}"
    for k, meta in (schema.get("properties") or {}).items():
        if k not in obj:
            continue
        want = meta.get("type")
        v = obj[k]
        ok = (
            want is None or want == "any"
            or (want == "string" and isinstance(v, str))
            or (want == "number" and isinstance(v, (int, float)) and not isinstance(v, bool))
            or (want == "integer" and isinstance(v, int) and not isinstance(v, bool))
            or (want == "boolean" and isinstance(v, bool))
            or (want == "array" and isinstance(v, list))
            or (want == "object" and isinstance(v, dict))
            or (want == "null" and v is None)
        )
        if not ok:
            return f"字段 {k} 类型应为 {want}，实际是 {type(v).__name__}"
    return ""


def _parse_json_text(text: str):
    """模型爱包 ```json 代码块或前后加解释：取第一个 { 到最后一个 } 再解析。"""
    s = (text or "").strip()
    if not s:
        return None, "输出为空"
    a, b = s.find("{"), s.rfind("}")
    if a < 0 or b <= a:
        return None, "输出里没有 JSON 对象"
    try:
        return json.loads(s[a:b + 1]), ""
    except json.JSONDecodeError as e:
        return None, f"不是合法 JSON：{e}"


# ---------------------------------------------------------------- 子代理循环

def run_subagent(run: SubagentRun, *, policy: Policy, board: TicketBoard,
                 llm: Callable, parent_turns: list[dict] | None = None,
                 emit: Emit | None = None) -> None:
    """在**当前线程**里把子代理的循环跑完，结果写回票据板。subprocess 模式下由 worker 调它。

    两种形态：
      · 普通子代理（policy.enable_delegation=False）：只能调收窄后的研究工具，干完交结论。
      · 可再派的子代理（policy.enable_delegation=True 且 role=delegator）：
        它也能 delegate_task（深度加一）、收下一层的通知、汇总后交差。
    开头的 try/except 是刻意的：子代理抛什么错都不能把父代理带崩——
    失败包成一条「未完成」通知送回父级，父级照常往下走。
    """
    emit = emit or _noop
    spec = run.spec
    started = time.perf_counter()
    deadline = started + max(0.1, float(spec.timeout_s))
    steps: list[dict] = []
    usage_total = {"prompt": 0, "completion": 0}
    schema_retried = 0
    delegator = bool(policy.enable_delegation and spec.role == "delegator")
    try:
        system = _role_prompt(spec, depth=run.depth, can_delegate=delegator)
        messages: list[dict] = [{"role": "system", "content": system}]
        if spec.context_mode == "fork" and parent_turns:
            # fork：复制父级已完成的轮次。带 tool_calls / tool_call_id 的只能整段搬，不能挑着搬
            messages.extend(parent_turns)
        messages.append({"role": "user", "content": spec.task})

        allowed = list(spec.tools) if spec.tools is not None else list(policy.parent_tools)
        if delegator:
            # 可再派的子代理：工具清单里加上派发类（不再给底层研究工具之外的东西）
            allowed = allowed + ["delegate_task", "check_subagent", "wait_subagent"]
        tool_schemas = T.openai_tools([n for n in allowed if n in T.TOOL_SPECS])
        if delegator:
            tool_schemas += [T.DELEGATE_SPEC, T.CHECK_SPEC, T.WAIT_SPEC]
        max_steps = max(0, int(spec.max_steps))
        step_no = 0

        while True:
            if time.perf_counter() > deadline:
                run.steps, run.usage = steps, usage_total
                board.fail(run, "timeout", f"超过墙钟超时 {spec.timeout_s}s，已收摊（跑了 {len(steps)} 步）", steps)
                emit({"type": "subagent_done", "id": run.id, "status": "timeout", "steps": len(steps)})
                return
            msg, usage = llm(messages, tools=tool_schemas,
                             timeout=max(1.0, deadline - time.perf_counter()))
            usage_total["prompt"] += usage.get("prompt", 0)
            usage_total["completion"] += usage.get("completion", 0)
            calls = getattr(msg, "tool_calls", None)

            if not calls or step_no >= max_steps:
                text = (msg.content or "").strip() if not calls else ""
                if calls:
                    # 步数用尽：一次「只准说话」的收尾
                    messages.append({"role": "user", "content":
                                     "（系统提示）工具调用次数已用完。请仅根据已经拿到的观察交差；"
                                     "拿不到就如实说拿不到。"})
                    msg, usage = llm(messages, tools=None)
                    usage_total["prompt"] += usage.get("prompt", 0)
                    usage_total["completion"] += usage.get("completion", 0)
                    text = (msg.content or "").strip()
                if spec.output_format == "json":
                    obj, err = _parse_json_text(text)
                    if not err:
                        err = _check_schema(obj, spec.output_schema)
                    if err and schema_retried < 1:
                        # 格式不合格只补写一遍（课件：Hermes「格式不合格只让补写一遍」）
                        schema_retried += 1
                        messages.append({"role": "assistant", "content": text})
                        messages.append({"role": "user", "content":
                                         f"（系统提示）上面的输出不合格：{err}。"
                                         "只输出 JSON，按 output_schema 的结构重写一遍，不要解释。"})
                        step_no = max_steps   # 补写那次仍是「说话」，不再调工具
                        continue
                    if err:
                        run.steps, run.usage, run.schema_retried = steps, usage_total, schema_retried
                        board.fail(run, "failed", f"JSON 产出不合格（补写过 {schema_retried} 次）：{err}", steps)
                        emit({"type": "subagent_done", "id": run.id, "status": "failed", "steps": len(steps)})
                        return
                    run.usage = usage_total
                    board.finish(run, answer=json.dumps(obj, ensure_ascii=False), steps=steps,
                                 structured=obj, schema_retried=schema_retried)
                    emit({"type": "subagent_done", "id": run.id, "status": "done",
                          "steps": len(steps), "answer": run.answer[:200]})
                    return
                run.usage = usage_total
                board.finish(run, answer=text, steps=steps, schema_retried=0)
                emit({"type": "subagent_done", "id": run.id, "status": "done",
                      "steps": len(steps), "answer": run.answer[:200]})
                return

            messages.append({"role": "assistant", "content": msg.content or "",
                             "tool_calls": [{"id": tc.id, "type": "function",
                                             "function": {"name": tc.function.name,
                                                          "arguments": tc.function.arguments}}
                                            for tc in calls]})
            for tc in calls:
                step_no += 1
                name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments or "{}")
                    perr = ""
                except json.JSONDecodeError as e:
                    args, perr = {}, f"参数不是合法 JSON：{e}"
                emit({"type": "sub_tool", "id": run.id, "step": step_no, "tool": name, "args": args})

                if perr:
                    res = {"ok": False, "error_type": "exec_error", "latency_ms": 0, "content": perr}
                elif delegator and name == "delegate_task":
                    # 再派一层：派前照样过笼子检查（深度 / 并发 / 权限 / 工具收窄）
                    res, child = _delegate(args, policy, board, parent_turns=_completed_only(messages),
                                           llm=llm, emit=emit, parent_id=run.id,
                                           depth=run.depth + 1)
                    if child is not None:
                        emit({"type": "spawn", "id": child.id, "parent": run.id, "role": child.spec.role,
                              "depth": child.depth, "isolation": child.isolation,
                              "context_mode": child.spec.context_mode,
                              "output_format": child.spec.output_format, "tools": child.spec.tools})
                elif delegator and name == "check_subagent":
                    rid = (args or {}).get("run_id") or ""
                    text = "\n".join(board.summary(r.id) for r in board.all()
                                     if r.parent_id == run.id) if not rid else board.summary(rid)
                    res = {"ok": True, "content": text, "error_type": None, "latency_ms": 0}
                elif delegator and name == "wait_subagent":
                    done = _wait_specific(board, (args or {}).get("run_id") or "",
                                          float((args or {}).get("timeout_s") or 30))
                    for r in done:
                        r.notified = True      # 已经内联给了结果，别再重复通知一遍
                    text = "\n\n".join(r.completion_text() for r in done) if done \
                        else "等到了超时，还没有子代理完成。"
                    res = {"ok": bool(done), "content": text,
                           "error_type": None if done else "timeout", "latency_ms": 0}
                elif name not in allowed:
                    # 越权：子代理没有这个工具（典型：普通子代理想再派子代理）
                    res = {"ok": False, "error_type": "denied", "latency_ms": 0,
                           "content": f"子代理没有工具 `{name}`。可用：{', '.join(allowed) or '（无）'}。"
                                      "权限只减不增：子代理不能调用父级未开放的工具。"}
                else:
                    res = T.dispatch(name, args)
                steps.append({"step": step_no, "tool": name, "args": args,
                              "ok": bool(res.get("ok")), "error_type": res.get("error_type"),
                              "observation": (res.get("content") or "")[:600]})
                messages.append({"role": "tool", "tool_call_id": tc.id,
                                 "content": res.get("content") or ""})

            # 可再派的子代理：领它的下一层完成通知（作为新的一轮 user 消息）
            if delegator:
                notes = board.pop_completions(parent_id=run.id)
                if notes:
                    for r in notes:
                        messages.append({"role": "user", "content":
                                         f"（子代理完成通知，新的一轮）\n{r.completion_text()}"})
                        emit({"type": "notification", "id": r.id, "status": r.status,
                              "parent": run.id})
    except Exception as e:  # 子代理的任何异常都只影响它自己
        run.steps, run.usage = steps, usage_total
        board.fail(run, "failed", f"{type(e).__name__}: {e}", steps)
        emit({"type": "subagent_done", "id": run.id, "status": "failed", "steps": len(steps)})


# ---------------------------------------------------------------- 主循环

@dataclass
class RunResult:
    question: str
    mode: str
    final_answer: str = ""
    steps: list[dict] = field(default_factory=list)
    subagents: list[dict] = field(default_factory=list)
    notifications: int = 0
    spawns: list[dict] = field(default_factory=list)
    total_ms: int = 0
    usage: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "question": self.question, "mode": self.mode, "final_answer": self.final_answer,
            "steps": self.steps, "subagents": self.subagents,
            "spawns": self.spawns, "notifications": self.notifications,
            "total_ms": self.total_ms, "usage": self.usage,
        }


def run_agent(question: str, *, llm: Callable | None = None, policy: Policy | None = None,
              emit: Emit | None = None, mode: str = "offline",
              board: TicketBoard | None = None) -> RunResult:
    """主循环：问模型 → 执行工具 / 派子代理 → 收完成通知 → 再问。

    llm 不传就按环境变量用真模型（要求 LLM_API_KEY）。
    """
    emit = emit or _noop
    if llm is None:
        from llm_client import chat as llm  # 真模型
    policy = policy or Policy()
    board = board or TicketBoard()
    import corpus
    started = time.perf_counter()

    system = PARENT_PROMPT.format(
        max_steps=policy.max_steps,
        companies="、".join(corpus.companies()), years="、".join(corpus.years()))

    parent_tool_names: list[str] = list(policy.parent_tools)
    can_delegate = policy.enable_delegation and policy.max_depth >= 1
    if can_delegate:
        parent_tool_names += ["delegate_task", "check_subagent", "wait_subagent"]
    tool_schemas = T.openai_tools([n for n in parent_tool_names if n in T.TOOL_SPECS])
    if can_delegate:
        tool_schemas += [T.DELEGATE_SPEC, T.CHECK_SPEC, T.WAIT_SPEC]

    messages: list[dict] = [
        {"role": "system", "content": system},
        {"role": "user", "content": question},
    ]
    result = RunResult(question=question, mode=mode)
    completed_turns: list[dict] = []   # 「已完成的轮次」：fork 时复制给子代理
    step_no = 0
    pending: list[str] = []            # 还在跑的子代理编号（直接子级）
    usage_total = {"prompt": 0, "completion": 0}

    emit({"type": "start", "mode": mode, "question": question, "tools": parent_tool_names,
          "policy": {"max_depth": policy.max_depth, "max_concurrent": policy.max_concurrent,
                     "max_steps": policy.max_steps, "sub_max_steps": policy.sub_max_steps,
                     "isolation": policy.isolation}})

    while step_no < policy.max_steps:
        # ① 收完成通知：作为「新的一轮」（user 消息）进来，不插在说到一半的话中间
        notes = board.pop_completions(parent_id=None)
        if notes:
            for r in notes:
                messages.append({"role": "user", "content":
                                 f"（子代理完成通知，新的一轮）\n{r.completion_text()}"})
                result.notifications += 1
                emit({"type": "notification", "id": r.id, "status": r.status})
                if r.id in pending:
                    pending.remove(r.id)
            completed_turns = _completed_only(messages)

        msg, usage = llm(messages, tools=tool_schemas)
        usage_total["prompt"] += usage.get("prompt", 0)
        usage_total["completion"] += usage.get("completion", 0)
        calls = getattr(msg, "tool_calls", None)

        if not calls:
            if pending and policy.wait_on_exit:
                # 主代理想收尾，但还有子在跑：等它们把结论送回来再收尾（不丢活）
                _wait_any(board, timeout_s=policy.sub_timeout_s)
                continue
            result.final_answer = (msg.content or "").strip()
            break

        messages.append({"role": "assistant", "content": msg.content or "",
                         "tool_calls": [{"id": tc.id, "type": "function",
                                         "function": {"name": tc.function.name,
                                                      "arguments": tc.function.arguments}}
                                        for tc in calls]})

        for tc in calls:
            step_no += 1
            name = tc.function.name
            try:
                args = json.loads(tc.function.arguments or "{}")
                perr = ""
            except json.JSONDecodeError as e:
                args, perr = {}, f"参数不是合法 JSON：{e}"
            emit({"type": "tool_start", "step": step_no, "tool": name, "args": args})

            if name == "delegate_task" and policy.enable_delegation:
                res, run = _delegate(args, policy, board, parent_turns=completed_turns,
                                     llm=llm, emit=emit, parent_id=None, depth=1)
                if run is not None:
                    pending.append(run.id)
                    info = {"id": run.id, "role": run.spec.role,
                            "context_mode": run.spec.context_mode,
                            "output_format": run.spec.output_format,
                            "tools": run.spec.tools if run.spec.tools is not None
                            else list(policy.parent_tools),
                            "max_steps": run.spec.max_steps, "isolation": run.isolation,
                            "depth": run.depth}
                    result.spawns.append(info)
                    emit({"type": "spawn", **info})
            elif name == "check_subagent" and policy.enable_delegation:
                rid = (args or {}).get("run_id") or ""
                text = "\n".join(board.summary(r.id) for r in board.all()
                                 if r.parent_id is None) if not rid else board.summary(rid)
                res = {"ok": True, "content": text, "error_type": None, "latency_ms": 0}
            elif name == "wait_subagent" and policy.enable_delegation:
                done = _wait_specific(board, (args or {}).get("run_id") or "",
                                      float((args or {}).get("timeout_s") or 30))
                for r in done:
                    r.notified = True          # 已经内联给了结果，别再重复通知一遍
                    if r.id in pending:
                        pending.remove(r.id)
                    result.notifications += 1
                    emit({"type": "notification", "id": r.id, "status": r.status})
                text = "\n\n".join(r.completion_text() for r in done) if done \
                    else "等到了超时，还没有子代理完成。"
                res = {"ok": bool(done), "content": text,
                       "error_type": None if done else "timeout", "latency_ms": 0}
            elif perr:
                res = {"ok": False, "content": perr, "error_type": "exec_error", "latency_ms": 0}
            elif name in T.IMPLS:
                res = T.dispatch(name, args)
            else:
                res = {"ok": False, "content": f"没有名为 {name} 的工具。可用：{', '.join(parent_tool_names)}。",
                       "error_type": "exec_error", "latency_ms": 0}

            result.steps.append({"step": step_no, "tool": name, "args": args,
                                 "ok": bool(res.get("ok")),
                                 "observation": (res.get("content") or "")[:600]})
            emit({"type": "tool_end", "step": step_no, "tool": name, "ok": bool(res.get("ok")),
                  "observation": (res.get("content") or "")[:300]})
            messages.append({"role": "tool", "tool_call_id": tc.id,
                             "content": res.get("content") or ""})
            # 「已完成的轮次」每步都刷新：fork 出来的子代理才看得到主代理刚查到的东西
            completed_turns = _completed_only(messages)
            if step_no >= policy.max_steps:
                break

    # 收尾前：还有子代理在跑就等完，把它们的结论并进来
    if pending and policy.wait_on_exit:
        for r in board.all():
            if r.status == "running":
                _wait_specific(board, r.id, timeout_s=policy.sub_timeout_s)
        for r in board.pop_completions(parent_id=None):
            result.notifications += 1
            messages.append({"role": "user", "content": f"（子代理完成通知，新的一轮）\n{r.completion_text()}"})
            emit({"type": "notification", "id": r.id, "status": r.status})

    if step_no >= policy.max_steps and not result.final_answer:
        messages.append({"role": "user", "content":
                         f"（系统提示）工具调用次数已用完（{step_no}/{policy.max_steps}）。"
                         "请仅根据上面已经拿到的信息回答用户；拿不到的部分明确说拿不到，不要编造。"})
        try:
            msg, usage = llm(messages, tools=None)
            result.final_answer = (msg.content or "").strip()
            usage_total["prompt"] += usage.get("prompt", 0)
            usage_total["completion"] += usage.get("completion", 0)
        except Exception as e:
            result.final_answer = f"（已达到最大步数 {policy.max_steps}，收尾失败：{type(e).__name__}）"

    result.subagents = [r.to_dict() for r in board.all()]
    result.total_ms = int((time.perf_counter() - started) * 1000)
    result.usage = usage_total
    emit({"type": "final", "result": result.to_dict()})
    return result


def _completed_only(messages: list[dict]) -> list[dict]:
    """给 fork 复制的「已完成轮次」：去掉 system 与末尾还没回答的工具调用。"""
    cut = len(messages)
    if messages and messages[-1].get("role") == "assistant" and messages[-1].get("tool_calls"):
        cut -= 1
    return list(messages[1:cut])


# ---------------------------------------------------------------- 派发

def _validate_delegation(args: dict, policy: Policy) -> tuple[str, str]:
    """派发前的硬检查（防失控的笼子）。返回 (error_type, message)；空串 = 通过。"""
    task = (args.get("task") or "").strip()
    if not task:
        return "bad_args", "task 不能为空：子代理看不到主对话，任务说明必须自包含。"
    if policy.max_depth < 1:
        return "denied", f"当前配置 max_depth={policy.max_depth}，不允许派子代理。"
    context_mode = args.get("context_mode") or "blank"
    if context_mode not in ("blank", "fork"):
        return "bad_args", f"context_mode 只能是 blank 或 fork（收到 {context_mode}）。"
    fmt = args.get("output_format") or "text"
    if fmt not in ("text", "json"):
        return "bad_args", f"output_format 只能是 text 或 json（收到 {fmt}）。"
    if fmt == "json" and not args.get("output_schema"):
        return "bad_args", "output_format=json 时必须给 output_schema（required / properties）。"
    asked = args.get("tools")
    if asked is not None:
        if not isinstance(asked, list) or not all(isinstance(t, str) for t in asked):
            return "bad_args", "tools 必须是字符串数组（工具名）。"
        banned = sorted(set(asked) & set(policy.forbidden_for_sub))
        if banned:
            return "denied", (f"权限只减不增：子代理不能拿 {', '.join(banned)}"
                              f"（派发 / 提问类工具永远禁给）。")
        wider = sorted(set(asked) - set(policy.parent_tools))
        if wider:
            return "denied", (f"权限只减不增：{', '.join(wider)} 不在父级可用工具里"
                              f"（父级：{', '.join(policy.parent_tools)}）。")
    return "", ""


def _delegate(args: dict, policy: Policy, board: TicketBoard, *,
              parent_turns: list[dict] | None, llm: Callable, emit: Emit,
              parent_id: str | None, depth: int):
    """执行一次 delegate_task：校验 → 登记 → 起跑（不等待）。返回 (回执, run|None)。"""
    err, msg = _validate_delegation(args, policy)
    if err:
        return {"ok": False, "content": f"未派发：{msg}", "error_type": err, "latency_ms": 0}, None

    if board.count_running() >= policy.max_concurrent:
        return {"ok": False, "content":
                f"未派发：同时最多 {policy.max_concurrent} 个子代理在跑，"
                f"请等它们回来（check_subagent / wait_subagent）再派。",
                "error_type": "denied", "latency_ms": 0}, None

    spec = SubagentSpec(
        task=args["task"].strip(),
        role=args.get("role") or "researcher",
        context_mode=args.get("context_mode") or "blank",
        output_format=args.get("output_format") or "text",
        output_schema=args.get("output_schema"),
        tools=list(args["tools"]) if args.get("tools") is not None else None,
        max_steps=int(args.get("max_steps") or policy.sub_max_steps),
        timeout_s=float(args.get("timeout_s") or policy.sub_timeout_s),
    )
    run = board.open(spec, depth=depth, parent_id=parent_id, isolation=policy.isolation)
    run.cfg = {"max_depth": policy.max_depth, "max_concurrent": policy.max_concurrent,
               "sub_max_steps": policy.sub_max_steps, "sub_timeout_s": policy.sub_timeout_s,
               "isolation": policy.isolation, "forbidden_for_sub": list(policy.forbidden_for_sub),
               "parent_tools": list(policy.parent_tools),
               "parent_turns_copied": len(parent_turns or []) if spec.context_mode == "fork" else 0}
    _launch(run, policy=policy, board=board, llm=llm, parent_turns=parent_turns, emit=emit)
    return {"ok": True, "content": run.receipt(), "error_type": None, "latency_ms": 0}, run


def _launch(run: SubagentRun, *, policy: Policy, board: TicketBoard, llm: Callable,
            parent_turns: list[dict] | None, emit: Emit) -> None:
    """按隔离方式起跑：thread = 同进程线程；subprocess = 独立解释器进程。"""
    if policy.isolation == "subprocess":
        t = threading.Thread(target=_run_in_subprocess, args=(run, policy, board, emit, llm),
                             daemon=True, name=f"sub-{run.id}")
    else:
        # 子代理自己那一层的 policy：深度减一；只有 max_depth>=2（还剩层数）时它才能再派
        sub_policy = Policy(
            max_depth=policy.max_depth - 1, max_concurrent=policy.max_concurrent,
            max_steps=run.spec.max_steps, sub_max_steps=policy.sub_max_steps,
            sub_timeout_s=run.spec.timeout_s, isolation="thread",
            forbidden_for_sub=policy.forbidden_for_sub, parent_tools=policy.parent_tools,
            enable_delegation=policy.max_depth - 1 >= 1,
        )

        def target():
            run_subagent(run, policy=sub_policy, board=board, llm=llm,
                         parent_turns=parent_turns, emit=emit)

        t = threading.Thread(target=target, daemon=True, name=f"sub-{run.id}")
    t.start()


def _run_in_subprocess(run: SubagentRun, policy: Policy, board: TicketBoard, emit: Emit,
                       llm: Callable | None = None) -> None:
    """独立进程隔离：另起 python 解释器 + 独立工作目录，用 stdin/stdout JSON 通信。"""
    import os
    import subprocess
    import sys
    import tempfile
    from pathlib import Path

    root = Path(__file__).resolve().parent
    payload = {
        "run_id": run.id,
        "spec": {"task": run.spec.task, "role": run.spec.role,
                 "context_mode": run.spec.context_mode,
                 "output_format": run.spec.output_format,
                 "output_schema": run.spec.output_schema,
                 "tools": run.spec.tools, "max_steps": run.spec.max_steps,
                 "timeout_s": run.spec.timeout_s},
        "policy": {"parent_tools": list(policy.parent_tools),
                   "sub_max_steps": policy.sub_max_steps,
                   "max_depth": max(0, policy.max_depth - 1)},
        "offline": bool(getattr(llm, "offline", False)),
        "depth": run.depth,
    }
    workdir = tempfile.mkdtemp(prefix=f"subagent-{run.id}-")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root)
    env["PYTHONIOENCODING"] = "utf-8"
    try:
        proc = subprocess.run([sys.executable, str(root / "worker.py")],
                              input=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                              capture_output=True, timeout=run.spec.timeout_s + 5,
                              cwd=workdir, env=env)
    except subprocess.TimeoutExpired:
        board.fail(run, "timeout", f"子进程超过 {run.spec.timeout_s}s 未返回，已终止。")
        emit({"type": "subagent_done", "id": run.id, "status": "timeout", "steps": len(run.steps)})
        return
    except Exception as e:
        board.fail(run, "failed", f"子进程启动失败：{type(e).__name__}: {e}")
        emit({"type": "subagent_done", "id": run.id, "status": "failed", "steps": 0})
        return
    out = proc.stdout.decode("utf-8", errors="replace").strip()
    try:
        data = json.loads(out.splitlines()[-1]) if out else {}
    except json.JSONDecodeError:
        data = {}
    if not data:
        board.fail(run, "failed",
                   f"子进程没有回 JSON（退出码 {proc.returncode}）："
                   f"{proc.stderr.decode('utf-8', 'replace')[:300]}")
    else:
        run.steps = data.get("steps") or []
        run.usage = data.get("usage") or {}
        run.schema_retried = int(data.get("schema_retried") or 0)
        if data.get("status") == "done":
            board.finish(run, answer=data.get("answer") or "", steps=run.steps,
                         structured=data.get("structured"),
                         schema_retried=run.schema_retried)
        else:
            board.fail(run, data.get("status") or "failed",
                       data.get("error") or "子进程失败", run.steps)
    emit({"type": "subagent_done", "id": run.id, "status": run.status,
          "steps": len(run.steps), "answer": (run.answer or "")[:200]})


# ---------------------------------------------------------------- 等（只在父级明确需要时）

def _wait_any(board: TicketBoard, timeout_s: float) -> None:
    deadline = time.time() + max(0.0, timeout_s)
    while time.time() < deadline:
        if any(r.status != "running" and not r.notified for r in board.all()):
            return
        time.sleep(0.02)


def _wait_specific(board: TicketBoard, run_id: str, timeout_s: float) -> list:
    deadline = time.time() + max(0.0, timeout_s)
    while time.time() < deadline:
        if run_id:
            r = board.get(run_id)
            if r is not None and r.status != "running":
                return [r]
        else:
            done = [x for x in board.all() if x.status != "running" and not x.notified]
            if done:
                return done
        time.sleep(0.02)
    return []