"""
共享状态（MainState）与隔离的子代理状态（SubagentState）。

架构要点（延续 week12 开源 Harness 对比课的 LangGraph 设计）：
  1. MainState 是主 Agent 的共享状态：
     - subagent_reports / token_usage / log 使用 Annotated[list, operator.add]，
       保证 12 个国家 Subagent 并行完成时结果安全拼接，互不覆盖。
  2. SubagentState 是每个派生国家 Subagent 的私有输入状态：
     - 每个 Subagent 只能看到自己负责的单个国家与任务说明，
       看不到其他国家 Subagent 的检索结果、上下文或草稿，做到真正的「互不影响」。
"""

from __future__ import annotations

import operator
from typing import Annotated, TypedDict


class SubagentState(TypedDict):
    country: str             # 本 Subagent 唯一负责的国家名（如 "中国"）
    focus_keys: list[str]    # 需要重点检索的维度键列表
    question: str            # 用户原始调研问题
    task_brief: str          # 主 Agent 规划器分派的聚焦要求
    live: bool               # True=调用 DeepSeek API（默认），False=离线确定性汇总
    top_k: int               # 单维度检索新闻上限


class MainState(TypedDict):
    question: str                                         # 用户原始问题
    requested_countries: list[str]                        # 可选：显式指定的国家子集（空表示从问题推断或全部12国）
    live: bool                                            # True=默认所有 Agent 调用 DeepSeek API
    top_k: int                                            # Subagent 单维度新闻条数上限
    scope: dict                                           # {"countries": [...], "focus_keys": [...], "focus_labels": [...], "unsupported": [...]}
    subagent_tasks: list[dict]                            # 主 Agent 规划出的各国派发任务清单
    subagent_reports: Annotated[list[dict], operator.add] # 各国 Subagent 回传的提炼结论 + 出处（并行拼接）
    draft: str                                            # 主 Agent 汇总对比报告
    review: dict                                          # 规则审查结果 {"passed": bool, "issues": [...]}
    loop_count: int                                       # 退回重写次数（上限 MAX_LOOPS=2）
    token_usage: Annotated[list[dict], operator.add]      # 每个 Agent 的 DeepSeek Token 消耗记录
    log: Annotated[list[str], operator.add]               # 逐节点运行日志
