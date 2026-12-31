"""
统一的轨迹（trajectory）格式（沿用 week11作业/common/trajectory.py，并为 subagent 扩展）。

一次问答产生了哪些工具往返、最终答了什么、花了多少 token，都落在这一份结构里；
演示脚本、会话记录、测试断言共用同一套字段，不再各写一份日志格式。

本周相对 week11 的两处扩展，都是为「派发 subagent」服务的：
  - Step.agent  一次工具往返由**哪个 agent** 发起（主 agent 为空，subagent 记其名字）
  - Step.sub    如果这一步是 dispatch_subagent，挂上子 agent 的完整子轨迹，
                便于回放「子 agent 自己查了哪些数据、怎么得出结论」。
"""

from dataclasses import dataclass, field, asdict
from typing import Any

# 工具失败的三种类型，留成有限枚举而不是自由文本，便于统计与断言。
ERROR_TYPES = ("exec_error", "empty", "timeout")


@dataclass
class Step:
    """一次「模型决策 → 工具执行 → 拿到观察」的完整往返。"""
    step: int
    thought: str = ""
    tool: str = ""
    args: dict[str, Any] = field(default_factory=dict)
    observation: str = ""
    ok: bool = True
    error_type: str | None = None
    latency_ms: int = 0
    tokens: dict[str, int] = field(default_factory=dict)
    # 发起这次工具往返的 agent：主 agent 留空，subagent 记其名字。
    agent: str = ""
    # 若这一步是 dispatch_subagent，这里挂子 agent 的子轨迹（否则为 None）。
    sub: dict | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Trajectory:
    """一次完整问答的轨迹。"""
    question: str
    mode: str
    steps: list[Step] = field(default_factory=list)
    final_answer: str = ""
    total_ms: int = 0
    total_tokens: dict[str, int] = field(default_factory=dict)
    # 本轮最终一次的块级 token 明细（用来看「agents 索引常驻要花多少」）。
    ledger: dict = field(default_factory=dict)
    # 本次运行最终的消息序列（role/content/kind/tool_name），给录制与回放用。
    turns: list[dict] = field(default_factory=list)
    # 原始 Turn 对象（带 tool_call_id / tool_calls）。多轮续接必须用它。
    raw_turns: list = field(default_factory=list)
    # 本次运行实际派发过的 subagent 记录（name / brief / summary / 子步骤 / token）。
    subagents: list[dict] = field(default_factory=list)

    def add(self, step: Step) -> None:
        self.steps.append(step)

    @property
    def step_count(self) -> int:
        return len(self.steps)

    @property
    def error_count(self) -> int:
        return sum(1 for s in self.steps if not s.ok)

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "mode": self.mode,
            "steps": [s.to_dict() for s in self.steps],
            "final_answer": self.final_answer,
            "total_ms": self.total_ms,
            "total_tokens": self.total_tokens,
            "step_count": self.step_count,
            "error_count": self.error_count,
            "ledger": self.ledger,
            "turns": self.turns,
            "subagents": self.subagents,
        }
