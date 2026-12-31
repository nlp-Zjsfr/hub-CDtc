"""离线自测：把课件「子代理六问」逐条钉成断言，不需要 API Key。

跑法： python selftest.py     （或 python demo.py --selftest）

覆盖（每条都对应 agent.py 里的一处实现）：
  1 初始上下文   blank 子代理不带主对话；fork 子代理带父级已完成轮次
  2 生命周期     delegate_task 立刻回执（不等子代理）；结论靠完成通知回来；通知只领一次
  3 预算与深度   max_depth=1 时子代理不许再派（越权被拒）；max_depth=0 时父级也不许派；
                 max_concurrent 到了再派会被拒；子代理步数上限生效
  4 工具与权限   子代理只拿到收窄后的工具；请求父级没有的工具被拒；请求派发类工具被拒
  5 产出        text 结论；json 按 schema 校验；不合格补写一次仍不合格就判失败
  6 隔离        thread 与 subprocess 两种都能跑通；子代理异常不把父代理带崩
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent import Policy, _check_schema, _parse_json_text, _validate_delegation, run_agent  # noqa: E402
from llm_client import make_offline_llm  # noqa: E402
from subagent import SubagentRun, SubagentSpec, TicketBoard  # noqa: E402

_ok = 0
_fail = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global _ok, _fail
    if cond:
        _ok += 1
        print(f"  [PASS] {name}")
    else:
        _fail += 1
        print(f"  [FAIL] {name}  {detail}")


def _res(status: str, answer: str = "", *, steps: list | None = None, usage: dict | None = None):
    """构造一条假的 chat() 返回值。"""
    return (SimpleNamespace(content=answer, tool_calls=None),
            usage or {"prompt": 0, "completion": 0})


def _tools_msg(calls: list[tuple[str, dict]]):
    msg = SimpleNamespace(
        content="",
        tool_calls=[SimpleNamespace(id=f"c{i}", type="function",
                                    function=SimpleNamespace(name=n, arguments=json.dumps(a, ensure_ascii=False)))
                    for i, (n, a) in enumerate(calls)],
    )
    return msg, {"prompt": 0, "completion": 0}


# ---------------------------------------------------------------- 1~6

def test_context_modes() -> None:
    print("\n== 1 初始上下文：blank 不带主对话 / fork 带已完成轮次 ==")
    from agent import run_subagent
    seen: dict[str, list[dict]] = {}

    def fake_llm(messages, tools=None, temperature=0.0, timeout=None):
        seen["last"] = messages
        return _res("done", "子代理结论")

    for mode in ("blank", "fork"):
        board = TicketBoard()
        spec = SubagentSpec(task="查 太极股份 2024 年营业收入", context_mode=mode,
                            max_steps=1, tools=["lookup_item"])
        run = board.open(spec, depth=1, parent_id=None, isolation="thread")
        parent_turns = [
            {"role": "user", "content": "主对话的问题"},
            {"role": "assistant", "content": "主对话的回答"},
        ]
        run_subagent(run, policy=Policy(enable_delegation=False), board=board, llm=fake_llm,
                     parent_turns=parent_turns, emit=None)
        msgs = seen["last"]
        check(f"{mode}: system 是子代理专门说明", msgs[0]["role"] == "system" and "你是子代理" in msgs[0]["content"])
        check(f"{mode}: 最后一条是任务说明", msgs[-1]["role"] == "user" and msgs[-1]["content"] == spec.task)
        has_parent = any(m["content"] == "主对话的问题" for m in msgs)
        if mode == "blank":
            check("blank: 不带主对话", not has_parent)
        else:
            check("fork: 带父级已完成轮次", has_parent and any(m["content"] == "主对话的回答" for m in msgs))
        check(f"{mode}: 状态 done", run.status == "done" and run.answer == "子代理结论")


def test_lifecycle() -> None:
    print("\n== 2 生命周期：立刻回执、异步完成、通知只领一次 ==")
    import threading
    from agent import _delegate

    policy = Policy(enable_delegation=True, max_depth=1)
    board = TicketBoard()
    gate = threading.Event()

    def slow_llm(messages, tools=None, temperature=0.0, timeout=None):
        if "你是子代理" in (messages[0].get("content") or ""):
            gate.wait(2.0)
            return _res("done", "慢子代理的结论")
        return _res("done", "父代理收尾")

    t0 = time.time()
    receipt, run = _delegate({"task": "查一个数", "tools": ["lookup_item"], "max_steps": 2},
                             policy, board, parent_turns=[], llm=slow_llm, emit=None,
                             parent_id=None, depth=1)
    elapsed_ms = int((time.time() - t0) * 1000)
    check("delegate_task 立刻返回回执（不等待子代理）", bool(receipt["ok"]) and elapsed_ms < 300,
          f"{elapsed_ms}ms")
    check("回执里有编号且状态还是 running", run.id in receipt["content"] and run.status == "running")
    # 还没完成：没有完成通知可领
    check("未完成时没有通知", board.pop_completions(parent_id=None) == [])
    gate.set()
    deadline = time.time() + 3
    while run.status == "running" and time.time() < deadline:
        time.sleep(0.01)
    notes = board.pop_completions(parent_id=None)
    check("完成后领到一次通知", [n.id for n in notes] == [run.id], str([n.id for n in notes]))
    check("通知只领一次（再领为空）", board.pop_completions(parent_id=None) == [])
    check("通知正文只有结论，不含子代理的中间步骤",
          "慢子代理的结论" in notes[0].completion_text() and "observation" not in notes[0].completion_text())


def test_limits() -> None:
    print("\n== 3 预算与深度：max_depth / max_concurrent / 步数上限 ==")
    policy = Policy(enable_delegation=True, max_depth=1)

    err, msg = _validate_delegation({"task": "   "}, policy)
    check("空 task 被拒（bad_args）", err == "bad_args", msg)

    err, _ = _validate_delegation({"task": "x", "tools": ["delegate_task"]}, policy)
    check("请求派发类工具被拒（权限只减不增）", err == "denied")
    err, _ = _validate_delegation({"task": "x", "tools": ["read_file"]}, policy)
    check("请求父级没有的工具被拒", err == "denied")
    err, _ = _validate_delegation({"task": "x", "tools": ["lookup_item"]}, policy)
    check("父级工具的子集被放行", err == "")

    err, _ = _validate_delegation({"task": "x", "context_mode": "snapshot"}, policy)
    check("context_mode 非法被拒", err == "bad_args")
    err, _ = _validate_delegation({"task": "x", "output_format": "json"}, policy)
    check("json 缺 output_schema 被拒", err == "bad_args")

    no_delegate = Policy(enable_delegation=True, max_depth=0)
    err, msg = _validate_delegation({"task": "x"}, no_delegate)
    check("max_depth=0 时禁止派发", err == "denied", msg)

    # 并发上限：max_concurrent=1，第一个还在跑时第二个必须被拒
    import threading
    from agent import _delegate
    board = TicketBoard()
    gate = threading.Event()

    def block_llm(messages, tools=None, temperature=0.0, timeout=None):
        if "你是子代理" in (messages[0].get("content") or ""):
            gate.wait(2.0)
            return _res("done", "x")
        return _res("done", "y")

    p1 = Policy(enable_delegation=True, max_depth=1, max_concurrent=1)
    r1, run1 = _delegate({"task": "a"}, p1, board, parent_turns=[], llm=block_llm,
                         emit=None, parent_id=None, depth=1)
    r2, run2 = _delegate({"task": "b"}, p1, board, parent_turns=[], llm=block_llm,
                         emit=None, parent_id=None, depth=1)
    check("max_concurrent=1：第二个派发被拒", r1["ok"] and (not r2["ok"]) and r2["error_type"] == "denied",
          str(r2))
    gate.set()
    deadline = time.time() + 3
    while run1.status == "running" and time.time() < deadline:
        time.sleep(0.01)

    # 子代理步数上限：只会调工具、不会收尾的模型 → 到上限被「只准说话」收尾
    from agent import run_subagent
    calls = {"n": 0}

    def looping_llm(messages, tools=None, temperature=0.0, timeout=None):
        # 永远想调 lookup_item（有工具就给 tool_calls）；不带工具时才说话
        if tools:
            calls["n"] += 1
            return _tools_msg([("lookup_item", {"company": "太极股份", "year": "2024", "item": "营业收入"})])
        return _res("done", "收尾回答")

    board2 = TicketBoard()
    spec = SubagentSpec(task="一直查数", max_steps=2, tools=["lookup_item"])
    run = board2.open(spec, depth=1, parent_id=None, isolation="thread")
    run_subagent(run, policy=Policy(enable_delegation=False), board=board2, llm=looping_llm, emit=None)
    check("子代理步数上限生效（工具调用次数 = max_steps）", len(run.steps) == 2, str(len(run.steps)))
    check("步数用尽后收尾（status=done）", run.status == "done" and run.answer == "收尾回答")


def test_permissions() -> None:
    print("\n== 4 工具与权限：子代理只拿到收窄后的工具、越权被拒 ==")
    seen_tools: list[list[str]] = []

    def llm(messages, tools=None, temperature=0.0, timeout=None):
        if "你是子代理" in (messages[0].get("content") or ""):
            seen_tools.append([t["function"]["name"] for t in (tools or [])])
            if not any(m.get("role") == "tool" for m in messages):
                # 第一轮：故意越权，想调 delegate_task
                return _tools_msg([("delegate_task", {"task": "再派一层"})])
            return _res("done", "知道越权被拒了，交差")
        return _res("done", "父代理")

    import threading
    from agent import _delegate
    board = TicketBoard()
    policy = Policy(enable_delegation=True, max_depth=1)
    _, run = _delegate({"task": "查一个数", "tools": ["lookup_item"], "max_steps": 2},
                       policy, board, parent_turns=[], llm=llm, emit=None, parent_id=None, depth=1)
    deadline = time.time() + 3
    while run.status == "running" and time.time() < deadline:
        time.sleep(0.01)
    check("子代理看到的工具就是收窄后的那一个", seen_tools and seen_tools[0] == ["lookup_item"],
          str(seen_tools))
    check("越权调用被拒并留下 denied 步骤",
          any(s["tool"] == "delegate_task" and s["error_type"] == "denied" for s in run.steps), str(run.steps))
    check("越权后子代理仍能正常交差", run.status == "done")


def test_outputs() -> None:
    print("\n== 5 产出：text / json 校验 / 不合格补写一次 ==")
    good = '```json\n{"company":"太极股份","items":[],"source":"p7"}\n```'
    schema = {"required": ["company", "items", "source"],
              "properties": {"company": {"type": "string"}, "items": {"type": "array"},
                             "source": {"type": "string"}}}
    obj, err = _parse_json_text(good)
    check("能从 ```json 代码块里抠出 JSON", err == "", err)
    check("schema 通过", _check_schema(obj, schema) == "")
    check("缺字段被查出", "缺少必填字段" in _check_schema({"company": "x"}, schema))
    check("类型不对被查出", "类型应为" in _check_schema({"company": 1, "items": [], "source": "s"}, schema))

    # 一个「第一次给错、第二次给对」的模型：校验应补写一次后通过
    state = {"n": 0}

    def flaky(messages, tools=None, temperature=0.0, timeout=None):
        state["n"] += 1
        if state["n"] == 1:
            return _res("done", '{"company": "太极股份"}')      # 缺 items/source
        check("补写提示词里说明了缺什么", "缺少必填字段" in messages[-1]["content"])
        return _res("done", '{"company": "太极股份", "items": [], "source": "年报第7页"}')

    from agent import run_subagent
    board = TicketBoard()
    spec = SubagentSpec(task="取数", output_format="json", output_schema=schema, max_steps=1)
    run = board.open(spec, depth=1, parent_id=None, isolation="thread")
    run_subagent(run, policy=Policy(enable_delegation=False), board=board, llm=flaky, emit=None)
    check("不合格补写一次后通过", run.status == "done" and run.schema_retried == 1
          and run.structured == {"company": "太极股份", "items": [], "source": "年报第7页"},
          f"status={run.status} retried={run.schema_retried} err={run.error}")

    # 永远不合格：补写一次仍不合格 → failed，且父级照常收场
    board2 = TicketBoard()
    run2 = board2.open(spec, depth=1, parent_id=None, isolation="thread")
    n = {"i": 0}

    def always_bad(messages, tools=None, temperature=0.0, timeout=None):
        n["i"] += 1
        return _res("done", "这不是 JSON")

    run_subagent(run2, policy=Policy(enable_delegation=False), board=board2, llm=always_bad, emit=None)
    check("补写一次仍不合格 → failed（不会无限补）", run2.status == "failed" and n["i"] == 2,
          f"status={run2.status} calls={n['i']}")
    check("失败原因写进记录", "JSON" in (run2.error or ""))


def test_isolation() -> None:
    print("\n== 6 隔离：线程与独立进程都能跑通，子代理异常不连累父代理 ==")
    q = "查 太极股份 2024 年的营业收入。"
    for isolation in ("thread", "subprocess"):
        res = run_agent(q, llm=make_offline_llm(),
                        policy=Policy(isolation=isolation, enable_delegation=True, max_depth=1))
        subs = res.subagents
        check(f"{isolation}: 派出了子代理且完成", len(subs) >= 1 and all(s["status"] == "done" for s in subs),
              str([(s["status"], s["error"][:80]) for s in subs]))
        check(f"{isolation}: 子代理结论进了父级答案（带页码）",
              any("第" in (s["answer"] or "") for s in subs) and "第" in res.final_answer,
              res.final_answer[:120])
        check(f"{isolation}: isolation 字段如实记录", all(s["isolation"] == isolation for s in subs))

    # 子代理抛异常：父代理不收影响
    import threading
    from agent import _delegate

    def boom(messages, tools=None, temperature=0.0, timeout=None):
        if "你是子代理" in (messages[0].get("content") or ""):
            raise RuntimeError("故意炸")
        return _res("done", "父代理照常收尾")

    board = TicketBoard()
    _, run = _delegate({"task": "查一个数"}, Policy(enable_delegation=True), board,
                       parent_turns=[], llm=boom, emit=None, parent_id=None, depth=1)
    deadline = time.time() + 2
    while run.status == "running" and time.time() < deadline:
        time.sleep(0.01)
    check("子代理异常 → 状态 failed 而不是把父代理带崩", run.status == "failed" and "RuntimeError" in run.error,
          f"status={run.status} err={run.error}")
    notes = board.pop_completions(parent_id=None)
    check("失败也作为一条通知送回父级", len(notes) == 1 and "failed" in notes[0].completion_text())


def test_end_to_end() -> None:
    print("\n== 端到端：真数字（离线脚本模型）与对照实验 ==")
    q = "对比太极股份与海康威视 2024 年的营业收入与研发投入占营业收入比例，各公司各派一个子代理去查。"
    res = run_agent(q, llm=make_offline_llm(), policy=Policy(enable_delegation=True, max_depth=1))
    joined = res.final_answer + " ".join(s["answer"] or "" for s in res.subagents)
    for want in ("7,836,223,365.82", "92,495,525,118.30", "7.53%", "12.83%"):
        check(f"数字来自年报切片：{want}", want in joined)
    check("两个子代理并行派出", len(res.spawns) == 2 and all(s["depth"] == 1 for s in res.subagents),
          str(len(res.spawns)))
    check("每个子代理都用 lookup_item 取数（不是模型写数字）",
          all(any(st["tool"] == "lookup_item" for st in s["steps"]) for s in res.subagents))
    check("父代理自己的工具步骤里没有取数（只派发）",
          all(st["tool"] in ("delegate_task", "check_subagent", "wait_subagent") for st in res.steps),
          str([st["tool"] for st in res.steps]))

    # 对照：关掉派发
    res0 = run_agent(q, llm=make_offline_llm(), policy=Policy(enable_delegation=False))
    check("对照（enable_delegation=False）：不派子代理", res0.subagents == [])
    check("对照：父代理工具清单里没有 delegate_task",
          "delegate_task" not in [s["tool"] for s in res0.steps])

    # 对照：max_depth=0 时连派发工具都不给父级（不会白转 10 步）
    res_d0 = run_agent("查 太极股份 2024 年营业收入。", llm=make_offline_llm(),
                       policy=Policy(max_depth=0, enable_delegation=True))
    check("max_depth=0：父级没有派发工具、也派不出子代理",
          res_d0.subagents == [] and all(
              st["tool"] in ("search_report", "lookup_item", "calculate", "query_graph")
              for st in res_d0.steps), str([st["tool"] for st in res_d0.steps]))

    # fork：带父级已完成轮次；blank：不带
    res_fork = run_agent("查 太极股份 2024 年营业收入。", llm=make_offline_llm(), policy=Policy(
        enable_delegation=True, max_depth=1))
    check("默认 blank：cfg.parent_turns_copied == 0",
          all(s["cfg"].get("parent_turns_copied") == 0 for s in res_fork.subagents))


def run_selftest() -> int:
    print(f"项目根：{ROOT}")
    test_context_modes()
    test_lifecycle()
    test_limits()
    test_permissions()
    test_outputs()
    test_isolation()
    test_end_to_end()
    total = _ok + _fail
    print(f"\n结果：{_ok} 通过 / {_fail} 失败（共 {total} 项）")
    return 0 if _fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(run_selftest())