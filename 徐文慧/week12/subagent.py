"""票据库（TicketBoard）：同一个进程里，父代理派出去的子代理任务都登记在这。

为什么需要它（而不是让子代理的返回值直接回到父循环）：
    异步派发时，delegate_task 先回一句「已启动 tm-...」，结果稍后才到。
    这中间必须有个地方存状态，否则父代理既查不到进度，也收不到结果。
    Hermes 的 delegate_task、DSH 的 subagent 是同一套思路：
    调用时只回执，完成通知以「新的一轮」送回来。

设计对应课件的「子代理六问」：
    生命周期    父代理不等：delegate_task 立刻返回，干完由通知回灌
    初始上下文  blank（空白对话，只给任务）/ fork（复制已完成轮次）
    预算与深度  派前先查：层深 max_depth、同时最多 max_concurrent、每次最多 max_steps
    工具与权限  子代理只拿收窄后的工具清单；delegation 工具本身默认禁给
    产出        text（一段结论）或 json（按 output_schema 校验，不合格只补写一次）
    隔离        run_in_thread（同进程线程）/ run_in_subprocess（独立进程 + 独立工作目录）
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any


def _now() -> str:
    return datetime.now().strftime("%H:%M:%S")


@dataclass
class SubagentSpec:
    """派发参数（父代理在 delegate_task 里填的部分）。"""

    task: str                       # 任务说明：子代理唯一必填的东西
    role: str = "researcher"        # 角色：决定 system 里那套专门说明
    context_mode: str = "blank"     # blank | fork（开工前给它看什么）
    output_format: str = "text"     # text | json（交回什么）
    output_schema: dict | None = None  # json 时的结构约束（name/required/properties）
    tools: list[str] | None = None  # 收窄后的工具清单；None = 用父级允许的全部
    max_steps: int = 4              # 子代理自己的步数上限（预算）
    timeout_s: float = 120.0        # 墙钟超时


@dataclass
class SubagentRun:
    """一次派发的完整记录。status 是状态机：running -> done | failed | timeout | cancelled。"""

    id: str
    spec: SubagentSpec
    depth: int
    parent_id: str | None
    isolation: str
    cfg: dict = field(default_factory=dict)   # 派发时的限制快照（层数/并发/工具白名单等）
    status: str = "running"
    started_at: str = field(default_factory=_now)
    finished_at: str = ""
    answer: str = ""                # 交回来的文本（json 模式下是校验后的 JSON 文本）
    structured: Any = None          # json 模式下解析后的对象
    steps: list[dict] = field(default_factory=list)
    error: str = ""
    usage: dict = field(default_factory=dict)
    notified: bool = False          # 完成通知是否已被父代理领走（防重复回灌）
    schema_retried: int = 0         # json 不合格补写了几次（上限 1）

    def to_dict(self) -> dict:
        d = asdict(self)
        # steps 里的轻量字段只留给日志，不撑爆父上下文
        return d

    def receipt(self) -> str:
        """调用时立刻回给父代理的那一句话（不要提前泄漏结果）。"""
        return (f"已启动子代理 {self.id}（角色 {self.spec.role}，{self.spec.context_mode} 上下文，"
                f"{self.isolation}，深度 {self.depth}，计划最多 {self.spec.max_steps} 步）。"
                f"父代理不必等待；完成后会以「新的一轮」把结论送回来，"
                f"中途可用 check_subagent 查进度。")

    def completion_text(self) -> str:
        """完成通知的正文：只交结论（父代理拿到的不是子代理的全部记忆）。"""
        head = f"[子代理 {self.id} 已完成 · 角色 {self.spec.role} · 用了 {len(self.steps)} 步]"
        if self.status != "done":
            return f"[子代理 {self.id} {self.status}] {self.error or '未产出结论'}"
        if self.spec.output_format == "json":
            return f"{head}\n{self.answer}"
        return f"{head}\n{self.answer}"


class TicketBoard:
    """线程安全的任务台账。一个父会话一块板；子代理共享父级的板（同一进程时）。"""

    def __init__(self) -> None:
        import threading
        self._lock = threading.Lock()
        self._runs: dict[str, SubagentRun] = {}

    # ---- 登记与状态 ---------------------------------------------------------
    def open(self, spec: SubagentSpec, *, depth: int, parent_id: str | None,
             isolation: str) -> SubagentRun:
        run = SubagentRun(
            id="tm-" + uuid.uuid4().hex[:6],
            spec=spec, depth=depth, parent_id=parent_id, isolation=isolation,
        )
        with self._lock:
            self._runs[run.id] = run
        return run

    def finish(self, run: SubagentRun, *, answer: str, steps: list[dict],
               structured: Any = None, schema_retried: int = 0) -> None:
        with self._lock:
            run.answer = answer
            run.structured = structured
            run.steps = steps
            run.schema_retried = schema_retried
            run.status = "done"
            run.finished_at = _now()

    def fail(self, run: SubagentRun, status: str, error: str, steps: list[dict] | None = None) -> None:
        with self._lock:
            run.status = status
            run.error = error
            run.steps = steps or run.steps
            run.finished_at = _now()

    # ---- 父代理能做的事 -----------------------------------------------------
    def get(self, run_id: str) -> SubagentRun | None:
        with self._lock:
            return self._runs.get(run_id)

    def running(self, parent_id: str | None = None) -> list[SubagentRun]:
        with self._lock:
            return [r for r in self._runs.values()
                    if r.status == "running" and (parent_id is None or r.parent_id == parent_id)]

    def count_running(self, parent_id: str | None = None) -> int:
        return len(self.running(parent_id))

    def pop_completions(self, parent_id: str | None = None) -> list[SubagentRun]:
        """领走「已完成但还没通知」的、属于这个父代理的子代理（通知只领一次）。"""
        with self._lock:
            out = []
            for r in self._runs.values():
                if r.status != "running" and not r.notified and r.parent_id == parent_id:
                    r.notified = True
                    out.append(r)
            return out

    def summary(self, run_id: str) -> str:
        """check_subagent 的返回：只给进度摘要，不给全部内部步骤。"""
        with self._lock:
            r = self._runs.get(run_id)
        if r is None:
            return f"没有编号为 {run_id} 的子代理。可用编号：{', '.join(self.ids()) or '（无）'}"
        if r.status == "running":
            tools = ", ".join(s.get("tool", "") for s in r.steps[-5:]) or "尚未调用工具"
            return f"{r.id} 仍在运行：角色 {r.spec.role}，已完成 {len(r.steps)} 步（{tools}）"
        if r.status == "done":
            return f"{r.id} 已完成（{r.status}）：\n{r.answer}"
        return f"{r.id} 未完成（{r.status}）：{r.error}"

    def ids(self) -> list[str]:
        with self._lock:
            return list(self._runs)

    def all(self) -> list[SubagentRun]:
        with self._lock:
            return list(self._runs.values())


def save_log(board: TicketBoard, path: Path, *, header: dict | None = None) -> Path:
    """把整块板写进 outputs/logs/*.json（每次运行覆盖）。"""
    payload = {"header": header or {}, "subagents": [r.to_dict() for r in board.all()]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    return path