"""
统一的轨迹（trajectory）格式。

一次 Agent 问答 = 若干个 Step；每个 Step 是「模型决策 → 工具执行 → 拿到观察」
的一次完整往返。前端和评测都只认这一份结构，所以循环换接入方式时，
展示层一行都不用改。
"""

from dataclasses import dataclass, field, asdict
from typing import Any

# 工具失败的三种类型，定成有限枚举而不是自由文本，前端据此上色、评测据此统计。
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
        }
