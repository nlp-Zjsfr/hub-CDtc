"""
把主 Agent 与动态派生国家 Subagent 连成一张 LangGraph StateGraph。

拓扑结构：
  START → planner（主Agent规划）
        ──(Send 并行派发，各用隔离 SubagentState)──▶ country_subagent × N（最多 12 国，互不影响）
        ──(全部汇合)──▶ aggregator（主Agent汇总与跨国对比）
        → reviewer（确定性规则审查）
        ──(通过 / 达退回上限)──▶ END
        ──(不通过，退回重写)──▶ aggregator
"""

from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from common.countries import ALL_COUNTRY_NAMES
from .nodes import aggregator, dispatch_subagents, planner, reviewer, route_after_review
from .state import MainState
from .subagent import country_subagent

# 给前端页面绘制架构 SVG 用的节点与边定义
GRAPH_SPEC = {
    "nodes": [
        {"id": "planner", "label": "主Agent·规划", "desc": "识别国家与四维焦点，生成隔离任务并派发"},
        {"id": "country_subagent", "label": "派生Subagent×12", "desc": "12国并行独立搜新闻并调DeepSeek提炼，互不影响"},
        {"id": "aggregator", "label": "主Agent·汇总对比", "desc": "汇合各国提炼结论，生成跨国四维对比报告"},
        {"id": "reviewer", "label": "主Agent·审查", "desc": "确定性核查覆盖率/出处/对比表，不通过则退回"},
    ],
    "countries": list(ALL_COUNTRY_NAMES),
    "edges": [
        {"from": START, "to": "planner"},
        {"from": "planner", "to": "country_subagent", "label": "Send 并行派发"},
        {"from": "planner", "to": "aggregator", "label": "超范围短路"},
        {"from": "country_subagent", "to": "aggregator", "label": "仅回传结论+出处"},
        {"from": "aggregator", "to": "reviewer"},
        {"from": "reviewer", "to": END, "label": "通过"},
        {"from": "reviewer", "to": "aggregator", "label": "退回重写"},
    ],
}


def build_graph():
    """编译并返回带 MemorySaver 检查点的多智能体图。"""
    g = StateGraph(MainState)
    g.add_node("planner", planner)
    g.add_node("country_subagent", country_subagent)
    g.add_node("aggregator", aggregator)
    g.add_node("reviewer", reviewer)

    g.add_edge(START, "planner")
    g.add_conditional_edges(
        "planner",
        dispatch_subagents,
        ["country_subagent", "aggregator"],
    )
    g.add_edge("country_subagent", "aggregator")
    g.add_edge("aggregator", "reviewer")
    g.add_conditional_edges(
        "reviewer",
        route_after_review,
        {"end": END, "aggregator": "aggregator"},
    )
    return g.compile(checkpointer=MemorySaver())
