"""
轨迹（trajectory）结构。

一次问答 = 若干步「模型决策 → 工具执行 → 回填观察」，最后收一个答案。
三种接入方式共用同一份结构，前端与评测脚本就只需要一套解析逻辑。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

# 工具失败的三种典型类型。定成有限枚举而不是自由文本，
# 评测与前端才能稳定地按类型统计，而不是去猜错误文本。
ERROR_TYPES = ("exec_error", "empty", "timeout")


@dataclass
class Step:
    """一次完整的「工具调用往返」。"""

    step: int
    thought: str = ""                      # 这一步之前模型说的话（可能是空）
    tool: str = ""
    args: dict[str, Any] = field(default_factory=dict)
    observation: str = ""                  # 工具返回给模型的文本
    ok: bool = True
    error_type: str | None = None
    latency_ms: int = 0
    tokens: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Trajectory:
    """一次问答的完整记录。"""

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

    @property
    def used_tools(self) -> list[str]:
        return [s.tool for s in self.steps]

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
            "used_tools": self.used_tools,
        }
