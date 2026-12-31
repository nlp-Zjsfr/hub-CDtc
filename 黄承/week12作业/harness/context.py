"""
上下文组装（沿用 week11作业/harness/context.py）。

它只回答一个问题：**这一轮到底把哪些内容放进窗口？**
常驻的三块（system 人设、工具清单、agents 索引）在这里与历史一起被计量。

本周的关键用法：**每个 subagent 用一份独立的 ContextManager**。
主 agent 的历史不会流进子 agent —— 子 agent 只看得到主 agent 给的那段 brief。
这就是「上下文隔离」：子 agent 查了多少数据、翻了多长的中间结果，
都不会撑大主 agent 的窗口；主 agent 只收到一把结论。

保留两种策略（够讲清楚取舍即可）：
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
    """token 计数：优先用真实 tokenizer，拿不到就退回按字数估算。"""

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
    `tool_calls` / `tool_call_id` 是为了承接原生 function calling。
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
    """账本里的一行。detail 给演示显示用。"""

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
        messages, ledger = cm.build(system=..., tools=..., agents_index=..., history=turns)
    """

    def __init__(self, budget: int = 64_000, *, reserve: int = 4_000,
                 threshold: float = 0.80, counter: TokenCounter | None = None,
                 strategy: str = "none"):
        if strategy not in STRATEGIES:
            raise ValueError(f"未知策略 {strategy}，可选 {STRATEGIES}")
        self.budget = budget
        self.reserve = reserve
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
              agents_index: str = "", history: list[Turn] | None = None) -> tuple[list[dict], Ledger]:
        history = list(history or [])
        ledger = Ledger(budget=self.budget, strategy=self.strategy,
                        exact_counter=self.counter.exact)

        fixed = {
            "system": self.counter.count(system),
            "tools": self.counter.count_json(tools) if tools else 0,
            "agents": self.counter.count(agents_index),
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
        if agents_index:
            head += "\n\n" + agents_index
        messages = [{"role": "system", "content": head}]
        messages.extend(t.to_message() for t in history)
        return messages, ledger

    # ── 压缩 ────────────────────────────────────────────────────────────────
    #
    # 两条底线：
    #   1. 用户原话不丢。
    #   2. 一次调用和它的结果是一个整体，要么都留、要么都拿掉。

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
