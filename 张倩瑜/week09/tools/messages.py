"""
工具返回 = 提示词。

四条硬规则，所有工具都走这里，不在各自文件里拼字符串：

1. 错误必须写全三要素：发生了什么、为什么、下一步怎么办。
2. 「库里没有」（empty）和「调用坏了」（exec_error / timeout）分两套措辞。
3. 成功必须带范围、来源、时间或模型标识；分数和向量只写工具真正算出的值。
4. 长列表截断，并写明总数。只说「格式错了」不算数，参数错误要给正确示例。
"""

from __future__ import annotations

import os
from datetime import datetime


def style() -> str:
    return (os.getenv("MESSAGE_STYLE", "full") or "full").strip().lower()


def _shrink(tag: str, headline: str) -> str | None:
    mode = style()
    if mode == "terse":
        return f"【{tag}】失败"
    if mode == "plain":
        return f"【{tag}】{headline}"
    return None


def ok_block(
    tag: str,
    headline: str,
    lines: list[str] | None = None,
    source: str | None = None,
    scope: str | None = None,
    as_of: str | None = None,
    note: str | None = None,
) -> str:
    out = [f"【{tag}】{headline}"]
    if lines:
        out.extend(lines)
    meta = []
    if scope:
        meta.append(f"范围：{scope}")
    if source:
        meta.append(f"来源：{source}")
    if as_of:
        meta.append(f"时间：{as_of}")
    if meta:
        out.append(" · ".join(meta))
    if note:
        out.append(note)
    return "\n".join(out)


def empty_block(tag: str, what: str, reasons: list[str], next_steps: list[str]) -> str:
    short = _shrink(tag, f"没有查到 {what}")
    if short is not None:
        return short
    lines = [f"【{tag}·暂无数据】没有查到 {what}。这不是程序故障，是范围内没有这个对象。"]
    if reasons:
        lines.append("可能原因：" + "；".join(reasons) + "。")
    lines.append("下一步：" + "；".join(next_steps) + "。")
    lines.append("注意：查不到就不要补一条血缘边，不要用记忆里的类名或分数填空。")
    return "\n".join(lines)


def fail_block(tag: str, what: str, why: str, next_steps: list[str]) -> str:
    short = _shrink(tag, what)
    if short is not None:
        return short
    lines = [f"【{tag}·调用失败】{what}"]
    lines.append(f"为什么：{why}")
    lines.append("下一步：" + "；".join(next_steps) + "。")
    lines.append("注意：这是调用失败，不代表血缘不存在，也不代表血缘存在。不要据此编造边或分数。")
    return "\n".join(lines)


def timeout_block(tag: str, what: str, limit_s: int, next_steps: list[str]) -> str:
    short = _shrink(tag, f"{what} 超时")
    if short is not None:
        return short
    lines = [f"【{tag}·超时】{what} 在 {limit_s} 秒内没有返回。"]
    lines.append("为什么：这一步被计时器打断，没有拿到完整结果。")
    lines.append("下一步：" + "；".join(next_steps) + "。")
    lines.append("注意：超时不是空结果。不要用上一次的分数或别的 class 顶上。")
    return "\n".join(lines)


def param_block(tool: str, field: str, expected: str, got: object, example: str) -> str:
    lines = [
        f"【参数错误】{tool} 的 {field} 不合法：期望 {expected}，收到 {got!r}。",
        f"正确写法示例：{example}",
        "下一步：按示例改参数后再调用一次。不要原样重发，也不要改去扫描整个仓库。",
    ]
    return "\n".join(lines)


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def num(v: float, nd: int = 4) -> str:
    """不用千分位逗号，避免模型抄写时错位。"""
    return f"{float(v):.{nd}f}"


def truncate(rows: list, limit: int) -> tuple[list, str]:
    if len(rows) <= limit:
        return rows, ""
    return rows[:limit], f"（仅显示前 {limit} 条，共 {len(rows)} 条。未显示的不要当成不存在，也不要自己补。）"
