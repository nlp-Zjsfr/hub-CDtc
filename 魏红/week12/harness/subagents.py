# -*- coding: utf-8 -*-
"""子代理：主代理手里的一组工具 + 后面一个管理器。

四条要求分别落在哪：
  子代理是一个工具、内部是独立的 Agent 循环   → spawn_agent → _run() 里新建一个 ReActAgent
  最后结果作为工具结果返回主代理             → wait_agent 的返回值（或自动送达的通知）
  子代理运行时不阻塞主代理                   → spawn 开一个线程后立刻返回编号
  只允许一层                                 → 子代理的工具箱是 base 工具箱，里面根本没有 spawn_agent
"""
import json
import threading
import time
from pathlib import Path

from .agent import ReActAgent, Tracer
from .toolbox import Tool, make_result

CHILD_PROMPT = """你是主代理派出的子代理，只完成下面交给你的这一项任务。
- 你看不到主代理和用户的对话，任务描述就是你知道的全部。
- 没有人可以提问。信息不够就按最合理的理解做，并在结论里写明假设。
- 查不到就写查不到，不要编造。
- 主代理只能看到你最后输出的这段话，看不到过程。所以最后要写成完整的结论：要点、关键数字、来源网址。"""

STATUS_TEXT = {"running": "运行中", "done": "完成", "step_limit": "步数用尽后收尾",
               "failed": "失败", "cancelled": "已取消"}


class SubAgentTask:
    def __init__(self, agent_id, task):
        self.id = agent_id
        self.task = task
        self.status = "running"
        self.answer = ""
        self.reported = False          # 结果是否已经进过主代理的对话
        self.started = time.perf_counter()
        self.seconds = 0.0
        self.agent = None
        self.done = threading.Event()
        self.cancel = threading.Event()

    def steps(self):
        return 0 if self.agent is None else self.agent.steps

    def elapsed(self):
        return self.seconds if self.done.is_set() else time.perf_counter() - self.started


class SubAgentManager:
    def __init__(self, llm, base_toolbox, tracer=None, max_running=4, max_total=8,
                 child_max_steps=6, wait_limit=180, max_result_chars=4000, trace_dir=None):
        self.llm = llm
        self.base_toolbox = base_toolbox.copy()   # 复制一份：之后给主代理加工具，不会漏给子代理
        self.tracer = tracer or Tracer(None)
        self.max_running = max_running
        self.max_total = max_total
        self.child_max_steps = child_max_steps
        self.wait_limit = wait_limit
        self.max_result_chars = max_result_chars
        self.trace_dir = Path(trace_dir) if trace_dir else None
        self.tasks = {}
        self._lock = threading.Lock()

    # ── 给主代理装工具 ──────────────────────────────────────────────
    def parent_toolbox(self):
        box = self.base_toolbox.copy()
        box.add(Tool(
            "spawn_agent",
            "派一个子代理在后台独立完成一项任务，立刻返回编号，不用等它做完。适合互不依赖、可以同时做的调查。"
            "子代理看不到当前对话，task 必须把背景、范围、要交付什么写全。很小的事自己做，不要派。",
            {"task": {"type": "string", "description": "完整的任务说明"}}, ["task"], self.spawn))
        box.add(Tool(
            "wait_agent",
            "等子代理做完并拿到结论。不填 agent_ids 表示等全部。超时会返回已完成的部分和仍在运行的编号。",
            {"agent_ids": {"type": "array", "items": {"type": "string"}, "description": "如 [\"sub-1\"]"},
             "timeout_seconds": {"type": "integer", "description": "最多等几秒，默认 60"}},
            [], self.wait, repeat_guard=False))
        box.add(Tool("list_agents", "查看每个子代理的状态、已用步数和耗时（不阻塞）。", {}, [],
                     self.list_agents, repeat_guard=False))
        box.add(Tool("cancel_agent", "取消一个还在运行、结果已经不需要的子代理。",
                     {"agent_id": {"type": "string"}}, ["agent_id"], self.cancel))
        return box

    # ── 四个工具的实现 ──────────────────────────────────────────────
    def spawn(self, task):
        task = str(task or "").strip()
        if not task:
            return make_result(False, "【参数错误】task 不能为空。", "param_error")
        with self._lock:
            running = 0
            for agent_id in self.tasks:
                if self.tasks[agent_id].status == "running":
                    running += 1
            if running >= self.max_running:
                return make_result(False, f"【未派出】已有 {running} 个子代理在运行（上限 {self.max_running}）。"
                                          "先用 wait_agent 收一个再派。", "limit")
            if len(self.tasks) >= self.max_total:
                return make_result(False, f"【未派出】本次任务最多派 {self.max_total} 个子代理，已用完。", "limit")
            item = SubAgentTask(f"sub-{len(self.tasks) + 1}", task)
            self.tasks[item.id] = item
        threading.Thread(target=self._run, args=(item,), daemon=True).start()
        return make_result(True, f"【已启动】{item.id}。它在后台运行，你可以继续做别的，之后用 wait_agent 取结论。")

    def wait(self, agent_ids=None, timeout_seconds=60):
        if isinstance(agent_ids, str):        # 模型有时把数组写成单个字符串
            agent_ids = [agent_ids]
        targets, unknown = self._select(agent_ids)
        if unknown:
            return make_result(False, f"【参数错误】没有这些子代理：{', '.join(unknown)}", "param_error")
        if not targets:
            return make_result(True, "当前没有子代理。")
        self._wait_for(targets, max(0, min(float(timeout_seconds), self.wait_limit)))
        parts = []
        still = []
        for item in targets:
            if not item.done.is_set():
                still.append(item.id)
            elif item.reported:
                parts.append(f"{item.id}：结论已经在上文给过了。")
            else:
                parts.append(self._report(item))
        if still:
            parts.append(f"仍在运行：{', '.join(still)}")
        return make_result(True, "\n\n".join(parts))

    def list_agents(self):
        if not self.tasks:
            return make_result(True, "当前没有子代理。")
        lines = []
        for agent_id in self.tasks:
            item = self.tasks[agent_id]
            lines.append(f"{item.id} {STATUS_TEXT[item.status]} 步数 {item.steps()} "
                         f"耗时 {item.elapsed():.1f}s 任务：{item.task[:40]}")
        return make_result(True, "\n".join(lines))

    def cancel(self, agent_id):
        item = self.tasks.get(agent_id)
        if item is None:
            return make_result(False, f"【参数错误】没有 {agent_id}", "param_error")
        if not self._finish(item, "cancelled", "（已取消）"):
            return make_result(True, f"{agent_id} 已经结束，无需取消。")
        item.cancel.set()
        item.reported = True
        return make_result(True, f"已取消 {agent_id}。")

    # ── 主代理循环用的三个接口（inbox）──────────────────────────────
    def collect_finished(self):
        """不阻塞：把做完但还没送达的结论拼成一条通知。"""
        parts = []
        for agent_id in list(self.tasks):
            item = self.tasks[agent_id]
            if item.done.is_set() and not item.reported:
                parts.append(self._report(item))
        if not parts:
            return ""
        return "（系统通知，不是用户发言）子代理已完成：\n\n" + "\n\n".join(parts)

    def has_unreported(self):
        for agent_id in list(self.tasks):
            if not self.tasks[agent_id].reported:
                return True
        return False

    def wait_all(self):
        """阻塞到全部交差；超过 wait_limit 的直接取消，保证主代理不会永远卡住。"""
        targets, _ = self._select(None)
        self._wait_for(targets, self.wait_limit)
        for item in targets:
            if self._finish(item, "cancelled", f"（超过 {self.wait_limit} 秒没做完，已取消）"):
                item.cancel.set()
        return self.collect_finished() or "（子代理没有新的结论）"

    def cancel_all(self):
        """主代理结束（或被打断）时调用：停主必须停子。"""
        for agent_id in list(self.tasks):
            item = self.tasks[agent_id]
            if self._finish(item, "cancelled", "（主代理结束，已取消）"):
                item.cancel.set()
                self.tracer.log(item.id, "主代理结束，已取消")

    # ── 内部 ────────────────────────────────────────────────────────
    def _run(self, item):
        self.tracer.log(item.id, f"启动：{item.task[:50]}")
        item.agent = ReActAgent(item.id, self.llm, self.base_toolbox.copy(), CHILD_PROMPT,
                                max_steps=self.child_max_steps, tracer=self.tracer,
                                cancel_event=item.cancel)
        result = item.agent.run(item.task)
        self._save_trace(item, result)
        if self._finish(item, result.status, result.answer):
            self.tracer.log(item.id, f"{STATUS_TEXT[result.status]}（{result.steps} 步）")

    def _finish(self, item, status, answer):
        """只有第一次结束算数：已取消的任务，线程后来跑完也不能把状态改回去。"""
        with self._lock:
            if item.done.is_set():
                return False
            item.status = status
            item.answer = answer
            item.seconds = time.perf_counter() - item.started
            item.done.set()
            return True

    def _select(self, agent_ids):
        if not agent_ids:
            agent_ids = list(self.tasks)
        targets = []
        unknown = []
        for agent_id in agent_ids:
            if agent_id in self.tasks:
                targets.append(self.tasks[agent_id])
            else:
                unknown.append(str(agent_id))
        return targets, unknown

    def _wait_for(self, targets, timeout):
        deadline = time.perf_counter() + timeout
        for item in targets:
            item.done.wait(max(0.0, deadline - time.perf_counter()))

    def _report(self, item):
        item.reported = True
        answer = item.answer
        if len(answer) > self.max_result_chars:
            head = int(self.max_result_chars * 0.7)
            tail = self.max_result_chars - head
            answer = answer[:head] + f"\n……（中间省略 {len(item.answer) - self.max_result_chars} 字）……\n" + answer[-tail:]
        return (f"【子代理 {item.id} · {STATUS_TEXT[item.status]} · {item.steps()} 步 · "
                f"{item.seconds:.1f}s】\n{answer}")

    def _save_trace(self, item, result):
        """子代理的过程不进主对话，但要落盘，出了问题能回看。"""
        if self.trace_dir is None:
            return
        try:
            self.trace_dir.mkdir(parents=True, exist_ok=True)
            data = {"id": item.id, "task": item.task, "status": result.status,
                    "steps": result.steps, "seconds": round(result.seconds, 2), "messages": result.messages}
            (self.trace_dir / f"{item.id}.json").write_text(
                json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        except OSError as e:
            self.tracer.log(item.id, f"轨迹没存下来：{e}")
