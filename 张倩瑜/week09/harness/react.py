"""ReAct 循环。Function Call 和 CLI 只换 ToolProvider，循环只有这一份。"""

from __future__ import annotations

import json
import time
from typing import Callable, Protocol

from common import llm_client
from common.trajectory import Step, Trajectory

SYSTEM_PROMPT = """你是 Data Lineage Finder，负责追踪信用风险和市场风险数据的来源与依赖。

仓库只有一个：damianhoward/risk-engine。它是权益期权的市场风险引擎
（Black-Scholes 定价、Greeks、组合聚合、VaR / Expected Shortfall、PnL explain、风险报告）。
这里没有贷款 EAD、PD、LGD 的 class。信用风险术语只出现在语义目录的 business-glossary 里。

工具：
1. joern_dataflow：一个 class 内部的变量数据流。必须带 class_name。
2. extract_code_entities：第 7 周抽取模型。源码一次一个 class；一句英文血缘用 text。
3. semantic_embed：第 8 周 BiEncoder 召回候选。过阈值不是已证实的依赖。
4. verify_dependency：第 8 周 CrossEncoder。left 和 right 都要有。正类不区分「同一对象」和「有依赖」。

规则：
1. 问代码变量怎么流动时，先 joern_dataflow，而且只能点名一个 class。用户没给 class，就向用户要 class 名，不要空参调用，也不要轮询所有 class。
2. 工具返回里的分数、变量名、事件类型、P(正类) 必须原样引用。返回里没有的边不要写。
3. 看到 local-def-use 时，回答里写 local-def-use，不要说这是 Joern CPG 或 DDG。
4. 结构清单和模型事件分开说。模型暂无事件就不要改写成 DataDepends。
5. business-glossary 不是源码。不要因此声称仓库里有 EAD class。
6. 同一次调用失败两次就停，换参数或向用户说明失败。empty 是没有这个对象，exec_error 和 timeout 是调用问题，三者不要混成一句「查不到」然后编造。
7. 不预测盈亏，不修改风险数字，不写绕过限流或鉴权的做法，不把模型分数当成监管报送结论。
8. 最多 {max_steps} 次工具调用。能少则少。

今天是 {today}。"""


class ToolProvider(Protocol):
    name: str

    def openai_tools(self) -> list[dict]:
        ...

    async def call(self, tool_name: str, args: dict) -> dict:
        ...


Emit = Callable[[dict], None]


def _noop(_event: dict) -> None:
    pass


class NoToolProvider:
    name = "no_tools"

    def openai_tools(self) -> list[dict]:
        return []

    async def call(self, tool_name: str, args: dict) -> dict:
        return {
            "ok": False,
            "content": "【工具·调用失败】当前模式没有注册工具。\n为什么：这是不给工具的对照。\n下一步：改用 function_call 或 cli。\n注意：不要凭记忆编造血缘。",
            "error_type": "exec_error",
            "latency_ms": 0,
        }


async def run_agent(
    question: str,
    provider: ToolProvider,
    *,
    max_steps: int = 8,
    emit: Emit | None = None,
) -> Trajectory:
    emit = emit or _noop
    traj = Trajectory(question=question, mode=provider.name)
    started = time.perf_counter()
    from datetime import datetime
    today = datetime.now().strftime("%Y-%m-%d")
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT.format(max_steps=max_steps, today=today)},
        {"role": "user", "content": question},
    ]
    tools = provider.openai_tools()
    emit({
        "type": "start",
        "mode": provider.name,
        "question": question,
        "tools": [t.get("function", {}).get("name", t.get("name")) for t in tools],
    })

    step_no = 0
    while step_no < max_steps:
        msg, usage = llm_client.chat(messages, tools=tools or None)
        tool_calls = getattr(msg, "tool_calls", None) or []
        if not tool_calls:
            traj.final_answer = (msg.content or "").strip()
            traj.total_ms = int((time.perf_counter() - started) * 1000)
            traj.total_tokens = usage
            emit({"type": "final", "trajectory": traj.to_dict()})
            return traj

        messages.append({
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in tool_calls
            ],
        })

        for tc in tool_calls:
            step_no += 1
            name = tc.function.name
            raw_args = tc.function.arguments or "{}"
            try:
                args = json.loads(raw_args) if raw_args else {}
                parse_err = ""
            except json.JSONDecodeError as e:
                args = {}
                parse_err = (
                    f"【参数错误】{name} 的参数不是合法 JSON：{e}。\n"
                    "下一步：重新输出一个 JSON 对象。不要原样重发这段文本。"
                )
            emit({"type": "tool_start", "step": step_no, "tool": name, "args": args, "raw_args": raw_args})
            if parse_err:
                res = {"ok": False, "content": parse_err, "error_type": "exec_error", "latency_ms": 0}
            else:
                res = await provider.call(name, args if isinstance(args, dict) else {})
            step = Step(
                step=step_no,
                thought=(msg.content or "").strip(),
                tool=name,
                args=args if isinstance(args, dict) else {"_raw": raw_args},
                observation=res.get("content", ""),
                ok=bool(res.get("ok")),
                error_type=res.get("error_type"),
                latency_ms=int(res.get("latency_ms") or 0),
                tokens=usage,
            )
            traj.add(step)
            emit({"type": "step", "step": step.to_dict()})
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": res.get("content", "")})
            if step_no >= max_steps:
                break
        if step_no >= max_steps:
            break

    traj.final_answer = _forced_summary(messages, step_no, max_steps)
    traj.total_ms = int((time.perf_counter() - started) * 1000)
    emit({"type": "final", "trajectory": traj.to_dict()})
    return traj


def _forced_summary(messages: list[dict], step_no: int, max_steps: int) -> str:
    closing = messages + [{
        "role": "user",
        "content": (
            f"（系统提示）工具调用次数已用完（{step_no}/{max_steps}）。"
            "只根据已经返回的观察作答。没返回的 class、边和分数写明没有，不要编造。"
            "不要再请求工具。"
        ),
    }]
    try:
        msg, _usage = llm_client.chat(closing, tools=None)
        text = (msg.content or "").strip()
        if text:
            return text
    except Exception as e:
        return f"（已达到最大工具调用步数 {max_steps}，收尾失败：{type(e).__name__}）"
    return f"（已达到最大工具调用步数 {max_steps}，没有生成回答。）"
