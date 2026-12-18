"""工具返回就是下一步的提示。空结果和调用失败分开写。"""

from __future__ import annotations


def ok_block(tag: str, headline: str, lines: list[str], source: str) -> str:
    body = "\n".join([f"【{tag}】{headline}", *lines, f"来源：{source}"])
    return body


def empty_block(tag: str, what: str, reasons: list[str], next_steps: list[str]) -> str:
    return "\n".join([
        f"【{tag}·暂无数据】没有查到 {what}。这是范围内没有命中，不是程序故障。",
        "可能原因：" + "；".join(reasons) + "。",
        "下一步：" + "；".join(next_steps) + "。",
        "注意：没有命中就不要补监管数字或关系。检索没返回，不等于这张图里「没有这条边」。",
    ])


def fail_block(tag: str, what: str, why: str, next_steps: list[str]) -> str:
    return "\n".join([
        f"【{tag}·调用失败】{what}",
        f"为什么：{why}",
        "下一步：" + "；".join(next_steps) + "。",
        "注意：这是调用失败。不要据此写成「条文里没有」或「条文里有」。",
    ])
