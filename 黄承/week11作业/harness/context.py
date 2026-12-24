"""
上下文组装（改自 week11-记忆与技能/code/harness/context.py，按本作业需要做了裁剪）。

它只回答一个问题：**这一轮到底把哪些内容放进窗口？**
常驻的三块（system 人设、工具清单、技能索引）在这里与历史一起被计量，
演示时可以指着账本说清楚「技能索引常驻要花多少 token」，这是本讲「渐进式披露」
在成本上看得见的一侧。

保留两种策略（够讲清楚取舍即可，不追求课上的完整对照组）：
  none      不压缩：全量放，撞预算就撞（对照组）
  truncate  硬截断：超预算就从最早的非用户消息开始丢，丢到装得下为止
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

STRATEGIES = ("none", "truncate")

# 换算系数：中文约 1.4 字/token，英文数字约 2.9 字符/token。
# 仅用于「预算水位判断」，不对外报账——真实用量以接口返回的 usage 为准。
CJK_PER_TOKEN = 1.39
ASCII_PER_TOKEN = 2.86


class TokenCounter:
    """token 计数：优先用真实 tokenizer，拿不到就退回按字数估算。

    `exact` 标明这次用的是哪种口径——估算的数不能和实测的数混着讲。
    """

    def __init__(self, tokenizer=None):
        self._tok = tokenizer

    @property
    def exact(self) -> bool:
        return self._tok is not None

    def count(self, text: str) -> int:
        if not text:
            return 0
        if self._tok is not None:
            enc = self._tok.encode(text, add_special_tokens=False)
            # tokenizers 库返回 Encoding（取 .ids）；AutoTokenizer 直接返回 id 列表
            return len(enc.ids) if hasattr(enc, "ids") else len(enc)
        cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
        other = len(text) - cjk
        return max(1, int(cjk / CJK_PER_TOKEN + other / ASCII_PER_TOKEN))

    def count_json(self, obj) -> int:
        return self.count(json.dumps(obj, ensure_ascii=False))


@dataclass
class Turn:
    """一条历史。

    `kind` 区分普通对话与工具结果，压缩时两者处理方式不同。
    `tool_calls` / `tool_call_id` 是为了承接原生 function calling：
    校验规则要求 assistant 带 tool_calls、tool 带 tool_call_id，
    少了这两个字段，压缩后拼出来的消息序列会直接 400。
    """

    role: str
    content: str
    kind: str = "chat"          # chat | tool_result
    tool_name: str = ""
    tool_calls: list | None = None
    tool_call_id: str = ""

    def to_message(self) -> dict:
        m = {"role": self.role, "content": self.content}
        if self.tool_calls:
            m["tool_calls"] = self.tool_calls
        if self.tool_call_id:
            m["tool_call_id"] = self.tool_call_id
        return m


@dataclass
class Block:
    """账本里的一行。detail 给演示显示用（如「3 个工具」）。"""

    name: str
    tokens: int
    detail: str = ""


@dataclass
class Ledger:
    blocks: list[Block] = field(default_factory=list)
    total: int = 0
    budget: int = 0
    strategy: str = "none"
    compacted: bool = False
    actions: list[dict] = field(default_factory=list)
    exact_counter: bool = False

    def add(self, name: str, tokens: int, detail: str = "") -> None:
        self.blocks.append(Block(name, tokens, detail))
        self.total += tokens

    def to_dict(self) -> dict:
        return {
            "blocks": [{"name": b.name, "tokens": b.tokens, "detail": b.detail} for b in self.blocks],
            "total": self.total,
            "budget": self.budget,
            "ratio": round(self.total / self.budget, 4) if self.budget else 0.0,
            "strategy": self.strategy,
            "compacted": self.compacted,
            "actions": self.actions,
            "exact_counter": self.exact_counter,
        }


class ContextManager:
    """一次问答的上下文组装器。

    用法：
        cm = ContextManager(budget=64_000, strategy="truncate")
        messages, ledger = cm.build(system=..., tools=..., skills_index=...,
                                    memory_block=..., history=turns)
    """

    def __init__(self, budget: int = 64_000, *, reserve: int = 4_000,
                 threshold: float = 0.80, counter: TokenCounter | None = None,
                 strategy: str = "none"):
        if strategy not in STRATEGIES:
            raise ValueError(f"未知策略 {strategy}，可选 {STRATEGIES}")
        self.budget = budget
        self.reserve = reserve
        # 到输入预算的 80% 才压，避免每轮都抖。
        self.threshold = threshold
        self.counter = counter or TokenCounter()
        self.strategy = strategy

    @property
    def input_budget(self) -> int:
        return self.budget - self.reserve

    @property
    def trigger(self) -> int:
        """开始压缩的水位：输入预算 × 阈值。"""
        return int(self.input_budget * self.threshold)

    def build(self, *, system: str, tools: list[dict] | None = None,
              skills_index: str = "", memory_block: str = "",
              history: list[Turn] | None = None) -> tuple[list[dict], Ledger]:
        history = list(history or [])
        ledger = Ledger(budget=self.budget, strategy=self.strategy,
                        exact_counter=self.counter.exact)

        fixed = {
            "system": self.counter.count(system),
            "tools": self.counter.count_json(tools) if tools else 0,
            "skills": self.counter.count(skills_index),
            "memory": self.counter.count(memory_block),
        }
        for name, tk in fixed.items():
            ledger.add(name, tk)

        before = self._tokens(history)
        history, dropped = self._compact(history, sum(fixed.values()))
        after = self._tokens(history)
        ledger.add("history", after, f"{len(history)} 条（压前 {before} tokens）")

        if dropped:
            ledger.compacted = True
            ledger.actions.append({
                "strategy": self.strategy,
                "history_before": before,
                "history_after": after,
                "turns_dropped": dropped,
                "saved": before - after,
            })

        head = system
        if skills_index:
            head += "\n\n" + skills_index
        if memory_block:
            head += "\n\n" + memory_block
        messages = [{"role": "system", "content": head}]
        messages.extend(t.to_message() for t in history)
        return messages, ledger

    # ── 压缩 ────────────────────────────────────────────────────────────────
    #
    # 两条规则不是优化，是「压完还能不能用」的底线：
    #   1. 用户原话不丢。它只有几十个 token，拿掉它却会让模型不知道要做什么。
    #      本作业里「用户」就是候选人，原话正是下一轮追问的依据。
    #   2. 一次调用和它的结果是一个整体，要么都留、要么都拿掉。
    #      只拿一半，下一次请求会因「tool 消息没有对应调用」被拒。
    # 拿取从最早的非用户单元开始，够停就停——最近的内容对当前任务最有用。

    @staticmethod
    def _units(history: list[Turn]) -> list[list[int]]:
        """把历史按下标切成单元：一次 assistant 调用 + 紧随其后的 tool 结果算一个。"""
        units: list[list[int]] = []
        i, n = 0, len(history)
        while i < n:
            j = i + 1
            if history[i].role in ("assistant", "tool"):
                while j < n and history[j].role == "tool":
                    j += 1
            units.append(list(range(i, j)))
            i = j
        return units

    def _tokens(self, turns: list[Turn]) -> int:
        return sum(self.counter.count(t.content) for t in turns)

    def _compact(self, history: list[Turn], fixed_total: int) -> tuple[list[Turn], int]:
        """按策略压缩，返回 (新历史, 被拿掉的消息条数)。没发生压缩时条数为 0。"""
        if self.strategy == "none" or not history:
            return history, 0
        if fixed_total + self._tokens(history) <= self.trigger:
            return history, 0

        removed: set[int] = set()

        def left() -> list[Turn]:
            return [t for i, t in enumerate(history) if i not in removed]

        for unit in self._units(history):
            if fixed_total + self._tokens(left()) <= self.trigger:
                break
            if len(unit) == 1 and history[unit[0]].role == "user":
                continue                     # 用户原话不丢
            removed.update(unit)
        return left(), len(removed)
