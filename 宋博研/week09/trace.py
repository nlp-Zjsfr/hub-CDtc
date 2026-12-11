"""轨迹记录：每一步的 thought / action / observation，可序列化。"""

import json
from dataclasses import dataclass, field, asdict


@dataclass
class Action:
    tool: str
    arguments: dict
    ok: bool = None
    error_code: str = None
    observation: str = ""
    repeat: int = 1


@dataclass
class Step:
    index: int
    thought: str = ""
    actions: list = field(default_factory=list)
    usage: dict = field(default_factory=dict)
    elapsed: float = 0.0


@dataclass
class Trace:
    user_input: str = ""
    steps: list = field(default_factory=list)
    final_answer: str = ""
    finished: bool = False
    stopped_reason: str = ""          # "answer" | "max_steps" | "llm_error" | "loop"
    usage: dict = field(default_factory=lambda: {"prompt": 0, "completion": 0})

    def add_step(self, step: Step):
        self.steps.append(step)
        for k in ("prompt", "completion"):
            self.usage[k] += step.usage.get(k, 0)

    @property
    def tool_calls(self):
        out = []
        for s in self.steps:
            for a in s.actions:
                out.append({"step": s.index, "tool": a.tool, "arguments": a.arguments,
                            "ok": a.ok, "error_code": a.error_code})
        return out

    def to_dict(self):
        return {
            "user_input": self.user_input,
            "steps": [
                {
                    "index": s.index,
                    "thought": s.thought,
                    "elapsed": s.elapsed,
                    "usage": s.usage,
                    "actions": [asdict(a) for a in s.actions],
                }
                for s in self.steps
            ],
            "final_answer": self.final_answer,
            "finished": self.finished,
            "stopped_reason": self.stopped_reason,
            "usage": self.usage,
        }

    def dump(self, path):
        from pathlib import Path
        Path(path).write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
