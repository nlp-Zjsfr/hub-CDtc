"""
统一的轨迹（trajectory）格式。

为什么三种接入方式（Function Call / CLI / MCP）要共用同一份结构：
  前端只有一套，评测脚本也只有一套。若每种方式各写一份日志格式，
  前端要写三个渲染分支、评测要写三套解析，后面每加一种接入方式就再翻一倍。
"""

from dataclasses import dataclass, field, asdict
from typing import Any

# 工具失败的三种类型。课上要专门演示这三种，所以定成有限枚举而不是自由文本。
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
    subagent: dict | None = None

    def to_dict(self) -> dict:
        data = asdict(self)
        if self.subagent is None:
            del data["subagent"]
        return data


@dataclass
class SubagentRun:
    """一次派发的结果和独立轨迹，以父代理的工具调用 ID 关联。"""
    agent_id: str
    parent_agent_id: str
    tool_call_id: str
    task: str
    status: str = "running"
    latency_ms: int = 0
    tokens: dict[str, int] = field(default_factory=dict)
    trajectory: "Trajectory | None" = None

    def summary(self) -> dict:
        return {
            "agent_id": self.agent_id,
            "parent_agent_id": self.parent_agent_id,
            "tool_call_id": self.tool_call_id,
            "task": self.task,
            "status": self.status,
            "latency_ms": self.latency_ms,
            "tokens": self.tokens,
            "steps": self.trajectory.step_count if self.trajectory is not None else None,
        }


def add_usage(total: dict[str, int], usage: dict[str, int]) -> None:
    for name, count in usage.items():
        total[name] = total.get(name, 0) + count


@dataclass
class Trajectory:
    """一次完整问答的轨迹。"""
    question: str
    mode: str
    steps: list[Step] = field(default_factory=list)
    final_answer: str = ""
    total_ms: int = 0
    total_tokens: dict[str, int] = field(default_factory=dict)
    # 上下文账本：本轮最终一次的块级 token 明细（界面上的预算条就画它）
    ledger: dict = field(default_factory=dict)
    # 每一轮组装时的账本快照：画「窗口占用随轮次上升」的曲线用这个
    context_rounds: list[dict] = field(default_factory=list)
    # 本次运行最终的消息序列（role/content/kind/tool_name），给录制与回放用。
    # 只存这五个字段：tool_calls 里那些 id 对回放没有意义，存了反而把文件撑大。
    turns: list[dict] = field(default_factory=list)
    # 原始 Turn 对象（带 tool_call_id / tool_calls）。多轮会话续接必须用它：
    # 服务端要把整段历史原样回传给接口，而 tool 消息缺了 tool_call_id 会被判 400。
    # 不进 to_dict——Turn 是运行时对象，不是可序列化的日志格式。
    raw_turns: list = field(default_factory=list)
    agent_id: str = ""
    parent_agent_id: str | None = None
    answer_ok: bool = False
    # total_tokens 保留末次用量口径，run_tokens 累计本代理的模型请求。
    run_tokens: dict[str, int] = field(default_factory=dict)
    subagents: list[SubagentRun] = field(default_factory=list)

    def add(self, step: Step) -> None:
        self.steps.append(step)

    @property
    def step_count(self) -> int:
        return len(self.steps)

    @property
    def error_count(self) -> int:
        return sum(1 for s in self.steps if not s.ok)

    @property
    def subagent_tokens(self) -> dict[str, int]:
        total: dict[str, int] = {}
        for child in self.subagents:
            add_usage(total, child.tokens)
        return total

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
            "context_rounds": self.context_rounds,
            "turns": self.turns,
            "agent_id": self.agent_id,
            "parent_agent_id": self.parent_agent_id,
            "answer_ok": self.answer_ok,
            "run_tokens": self.run_tokens,
            "subagent_tokens": self.subagent_tokens,
            "subagents": [
                {**child.summary(),
                 "trajectory": child.trajectory.to_dict() if child.trajectory else None}
                for child in self.subagents
            ],
        }
