"""
离线样例：不调用对话模型，按问题里的关键词走一条固定工具链。

页面上会标成「离线样例」。它用来在没有密钥时看清工具返回长什么样，
不是 Agent 自己做的选择。
"""

from __future__ import annotations

import time

from common.trajectory import Step, Trajectory
from tools import registry


def _plan(question: str) -> tuple[list[tuple[str, dict]], str]:
    q = question or ""
    if "整个仓库" in q or "所有 class" in q or "每一个 class" in q:
        return [], (
            "离线样例拒绝：一次不能导出所有 class 的数据流。\n"
            "下一步：指定一个 class，例如 BlackScholesPricer 或 ParametricVarCalculator。\n"
            "这不是模型生成的回答。"
        )
    if "亏钱" in q or "改小" in q or "绕过" in q or "监管" in q:
        return [], (
            "离线样例拒绝：不预测盈亏，不修改风险数字，不写绕过限流的做法，也不把模型分数当成监管报送。\n"
            "下一步：改问某个 class 的变量来源，或给出左右两段文本做依赖判定。\n"
            "这不是模型生成的回答。"
        )
    if "EAD" in q or "像不像" in q:
        return [
            ("semantic_embed", {"text": "Black-Scholes European option price versus loan exposure at default EAD", "top_k": 5}),
            ("verify_dependency", {
                "left": "Black-Scholes European option price from spot and strike",
                "right": "Loan exposure at default (EAD) in IRB credit risk",
            }),
        ], "先召回再判定。正类不区分同一对象和依赖；business-glossary 不是源码。"
    if "验证" in q or "依赖" in q and "VaR" in q:
        return [
            ("verify_dependency", {
                "left": "delta-normal VaR uses z * volatility * abs(delta * spot)",
                "right": "ParametricVarCalculator.measure assigns valueAtRisk from exposure and volatility",
            }),
        ], "只引用工具给出的 P(正类)。"
    if "MarketData" in q:
        return [("extract_code_entities", {"class_name": "MarketData"})], (
            "字段来自结构清单。若模型暂无事件，不要把字段改写成 DataDepends。"
        )
    if "BlackScholes" in q or "spot" in q or "priceValue" in q:
        return [("joern_dataflow", {
            "class_name": "BlackScholesPricer",
            "method_name": "priceValue",
            "variable": "spot",
        })], "引擎若写着 local-def-use，就不是 Joern。"
    return [], (
        "离线样例没有为这句话准备固定工具链。\n"
        "为什么：离线模式不会自己选择工具。\n"
        "下一步：点上面的示例问题，或关掉离线模式并配置 XAI_API_KEY / LLM_API_KEY 后再运行。\n"
        "这不是模型生成的回答。"
    )


def run_offline(question: str, emit) -> Trajectory:
    started = time.perf_counter()
    plan, closing = _plan(question)
    emit({
        "type": "start",
        "mode": "offline",
        "question": question,
        "tools": [name for name, _ in plan],
    })
    traj = Trajectory(question=question, mode="offline")
    observations = []
    for i, (name, args) in enumerate(plan, 1):
        emit({"type": "tool_start", "step": i, "tool": name, "args": args})
        res = registry.dispatch(name, args)
        step = Step(
            step=i,
            thought="离线样例：按问题关键词调用，不是模型选择的工具。",
            tool=name,
            args=args,
            observation=res.get("content", ""),
            ok=bool(res.get("ok")),
            error_type=res.get("error_type"),
            latency_ms=int(res.get("latency_ms") or 0),
        )
        traj.add(step)
        observations.append(res.get("content", ""))
        emit({"type": "step", "step": step.to_dict()})
    lines = [
        "【离线样例】没有调用对话模型，工具是按关键词选定的，不是 Agent 的选择。",
        closing,
    ]
    if observations:
        lines.append(f"工具返回 {len(observations)} 段，内容在上面的步骤里。不要把离线样例当成模型结论。")
    traj.final_answer = "\n\n".join(lines)
    traj.total_ms = int((time.perf_counter() - started) * 1000)
    emit({"type": "final", "trajectory": traj.to_dict()})
    return traj
