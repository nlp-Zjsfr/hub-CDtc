# -*- coding: utf-8 -*-
"""离线自检：假模型 + 假工具，不联网、不需要 Key。  python selfcheck.py"""
import json
import sys
import tempfile
import time
from pathlib import Path

import demo
from harness.agent import ReActAgent
from harness.llm import Reply, ToolCall
from harness.subagents import SubAgentManager
from harness.toolbox import Tool, Toolbox, make_result

passed = 0
failed = 0


def check(name, condition, detail=""):
    global passed, failed
    if condition:
        passed += 1
        print(f"  ✓ {name}")
    else:
        failed += 1
        print(f"  ✗ {name}  {detail}")


def nap(seconds=0.3):
    time.sleep(float(seconds))
    return make_result(True, "RAW-MATERIAL 很长的原始材料")


def box_with_nap():
    box = Toolbox()
    box.add(Tool("nap", "睡一会儿", {"seconds": {"type": "number"}}, [], nap))
    return box


def child_llm(messages, tools):
    """子代理：按任务文字决定行为。"""
    task = messages[1]["content"]
    if task == "boom":
        raise RuntimeError("模型接口挂了")
    if task == "loop":
        if tools is None:
            return Reply("步数用完后的结论")
        return Reply("", [ToolCall(f"l{len(messages)}", "nap", json.dumps({"seconds": 0.001 * len(messages)}))])
    if task == "spawn":
        if messages[-1]["role"] != "tool":
            return Reply("", [ToolCall("s", "spawn_agent", '{"task": "x"}')])
        return Reply("工具返回：" + messages[-1]["content"])
    if task == "long":
        return Reply("A" * 9000)
    if messages[-1]["role"] != "tool":
        seconds = float(task.split()[1]) if task.startswith("nap ") else 0.3
        return Reply("", [ToolCall("n", "nap", json.dumps({"seconds": seconds}))])
    return Reply("结论：" + task)


def new_manager(**kwargs):
    return SubAgentManager(child_llm, box_with_nap(), **kwargs)


def legal(messages):
    """每个 tool_call 都有对应的 tool 结果，且紧跟在后面。"""
    i = 0
    while i < len(messages):
        calls = messages[i].get("tool_calls")
        if calls:
            for c in calls:
                i += 1
                if i >= len(messages) or messages[i]["role"] != "tool" or messages[i]["tool_call_id"] != c["id"]:
                    return False
        elif messages[i]["role"] == "tool":
            return False
        i += 1
    return True


def main():
    print("[1] 只允许一层")
    manager = new_manager()
    parent_names = manager.parent_toolbox().names()
    check("主代理有 spawn/wait/list/cancel",
          all(n in parent_names for n in ["spawn_agent", "wait_agent", "list_agents", "cancel_agent"]))
    check("子代理的工具箱里没有这四个", manager.base_toolbox.names() == ["nap"], str(manager.base_toolbox.names()))
    manager.spawn("spawn")
    text = manager.wait()["content"]
    check("子代理硬调 spawn_agent 会得到「没有这个工具」", "没有名为 spawn_agent" in text, text)
    check("因此总共只有 1 个子代理", len(manager.tasks) == 1)

    print("[2] 不阻塞、并行")
    manager = new_manager()
    started = time.perf_counter()
    manager.spawn("nap 0.6")
    check("spawn 立刻返回", time.perf_counter() - started < 0.2)
    parent_box = manager.parent_toolbox()
    parent_box.dispatch("nap", {"seconds": 0.05})
    check("主代理能在子代理运行时调别的工具", manager.tasks["sub-1"].status == "running")
    manager.spawn("nap 0.6")
    manager.spawn("nap 0.6")
    manager.wait()
    spent = time.perf_counter() - started
    check("3 个 0.6 秒的子代理总共不到 1.4 秒", spent < 1.4, f"{spent:.2f}s")

    print("[3] 只回结论、长度受限、轨迹落盘")
    with tempfile.TemporaryDirectory() as folder:
        manager = new_manager(trace_dir=folder, max_result_chars=1000)
        manager.spawn("hello")
        text = manager.wait()["content"]
        check("主代理拿到结论", "结论：hello" in text)
        check("拿不到子代理的原始材料", "RAW-MATERIAL" not in text)
        trace = (Path(folder) / "sub-1.json").read_text(encoding="utf-8")
        check("原始材料在轨迹文件里能回看", "RAW-MATERIAL" in trace)
        manager.spawn("long")
        text = manager.wait(["sub-2"])["content"]
        check("超长结论被截断并注明", len(text) < 1200 and "中间省略" in text, str(len(text)))
    check("同一结论第二次 wait 不重复塞进对话", "已经在上文给过了" in manager.wait(["sub-1"])["content"])

    print("[4] 出错、超限、超时、取消")
    manager = new_manager(child_max_steps=3)
    manager.spawn("boom")
    text = manager.wait()["content"]
    check("子代理的模型挂了 → 状态失败，不影响主代理", "失败" in text and "模型接口挂了" in text, text)
    manager.spawn("loop")
    text = manager.wait(["sub-2"])["content"]
    check("子代理步数用尽 → 强制收尾", "步数用尽后收尾" in text and "步数用完后的结论" in text, text)
    manager = new_manager(max_running=2, max_total=3)
    manager.spawn("nap 0.3")
    manager.spawn("nap 0.3")
    check("同时运行数超限被拒", manager.spawn("nap 0.3")["error_type"] == "limit")
    manager.wait()
    manager.spawn("nap 0.05")
    manager.wait()
    check("总数超限被拒", manager.spawn("nap 0.05")["error_type"] == "limit")
    manager = new_manager()
    manager.spawn("nap 1.0")
    text = manager.wait(timeout_seconds=0.1)["content"]
    check("wait 超时返回「仍在运行」", "仍在运行：sub-1" in text, text)
    manager.cancel("sub-1")
    time.sleep(1.2)
    check("取消后，线程跑完也不会把状态改回去", manager.tasks["sub-1"].status == "cancelled")
    check("不存在的编号给出参数错误", manager.wait(["sub-9"])["error_type"] == "param_error")
    manager = new_manager(wait_limit=0.1)
    manager.spawn("nap 1.0")
    check("wait_all 超过上限就取消，主代理不会卡死", "已取消" in manager.wait_all())

    print("[5] 主代理循环")

    def hasty_parent(messages, tools):
        """派完就想收尾，不调 wait_agent。"""
        if messages[0]["content"] != "P":
            return child_llm(messages, tools)
        if not any(m.get("tool_calls") for m in messages):
            return Reply("", [ToolCall("a", "spawn_agent", '{"task": "nap 0.3"}')])
        if "结论：nap 0.3" in json.dumps(messages, ensure_ascii=False):
            return Reply("看到结论了")
        return Reply("我先收尾了")

    manager = SubAgentManager(hasty_parent, box_with_nap())
    parent = ReActAgent("main", hasty_parent, manager.parent_toolbox(), "P", inbox=manager)
    result = parent.run("go")
    check("模型忘了收结果时，循环先等齐再让它回答", result.answer == "看到结论了", result.answer)
    check("消息序列合法", legal(result.messages))

    def patient_parent(messages, tools):
        count = 0
        for m in messages:
            if m.get("tool_calls"):
                count += 1
        if count < 4:
            return Reply("", [ToolCall(f"w{count}", "list_agents", "{}")])
        return Reply(messages[-1]["content"])

    manager = new_manager()
    parent = ReActAgent("main", patient_parent, manager.parent_toolbox(), "P", inbox=manager)
    result = parent.run("go")
    check("反复查状态不会被当成原地打转拦掉", "已拦截" not in result.answer, result.answer)

    def crashing_parent(messages, tools):
        if not any(m.get("tool_calls") for m in messages):
            return Reply("", [ToolCall("a", "spawn_agent", '{"task": "nap 0.5"}')])
        raise RuntimeError("主代理的模型挂了")

    manager = new_manager()
    parent = ReActAgent("main", crashing_parent, manager.parent_toolbox(), "P", inbox=manager)
    result = parent.run("go")
    manager.cancel_all()
    check("主代理失败 → 状态 failed", result.status == "failed")
    check("停主必须停子", manager.tasks["sub-1"].status == "cancelled")

    print("[6] 演示脚本整体")
    result, manager, tracer = demo.run_demo(sink=None)
    check("三个子代理都完成", len(manager.tasks) == 3 and all(t.status == "done" for t in manager.tasks.values()))
    check("并行：整体不到 2.5 秒（串行约 3 秒）", result.seconds < 2.5, f"{result.seconds:.2f}s")
    check("主对话里没有原始搜索材料", "原始材料" not in json.dumps(result.messages, ensure_ascii=False))
    check("演示的消息序列合法", legal(result.messages))

    print(f"\n结果：{passed} 通过 / {failed} 失败")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
