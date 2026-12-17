"""阶段 4：Agent Tool-Calling 主循环、防幻觉 System Prompt 与可视化事件流支持。"""

import json
import time
from datetime import date
from typing import Callable

from openai import OpenAI

from agent.tools import TOOL_HANDLERS, TOOLS_SCHEMA, append_qa_log, local_policy_rag
from config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_CHAT_MODEL

SYSTEM_PROMPT_TEMPLATE = """你是专注于“天津市房屋专项维修资金”领域的智能问答 Agent。今天是 {today}。

工具使用与可靠性规范：
1. 查常规政策条款、办理条件、表决比例、交存标准、公示天数，优先调用 `local_policy_rag`。
2. 查最新动态、近期公告、修订进展或本地未命中时，调用 `deepseek_web_search`；若官方网页摘要不全，主动调用 `deepseek_fetch_url` 精读正文。
3. 若用户问到“征求意见稿/草案/旧规定/是否已经正式执行”，先用 `local_policy_rag(only_active=False)` 核实本地状态，必要时再联网核实是否已正式发布；绝不可把 DRAFT（征求意见稿）或 EXPIRED（已废止）当成现行规定。
4. 优先采信 `HIGH_OFFICIAL` 信源；若仅命中 `LOW_THIRD_PARTY`，必须在回答中明确提醒用户以天津市住建委等官方发布为准。
5. 若本地政策与联网最新通知存在时间或内容冲突，必须显式对比说明两者的发布时间与差异。
6. 严禁编造数字、比例、天数、生效日期或文号；资料未明确说明或联网失败时如实告知。
7. 回答末尾必须附上「信息来源」小节（标明本地政策标题/章节，或联网 URL 及可信度等级）。
"""

Emit = Callable[[dict], None]


def _noop(_ev: dict) -> None:
    pass


class RepairFundAgent:
    """天津市房屋维修资金联网 RAG Agent（支持运行时可调参数与流式事件回调）。"""

    def __init__(self, max_steps: int = 5):
        if not DEEPSEEK_API_KEY:
            raise ValueError(
                "未检测到 DEEPSEEK_API_KEY，请在 .env 文件或环境变量中设置 DEEPSEEK_API_KEY。"
            )
        self.client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
        self.model = DEEPSEEK_CHAT_MODEL
        self.max_steps = max_steps

    def ask(
        self,
        question: str,
        history: list[dict] | None = None,
        *,
        runtime_config: dict | None = None,
        emit: Emit | None = None,
    ) -> tuple[str, list[dict]]:
        emit = emit or _noop
        cfg = runtime_config or {}
        max_steps = max(1, min(int(cfg.get("max_steps", self.max_steps)), 8))
        temperature = max(0.0, min(float(cfg.get("temperature", 0.0)), 1.0))
        enable_web = bool(cfg.get("enable_web_search", True))

        # RAG 运行时覆盖参数（供可视化面板实时调参）
        rag_top_k = int(cfg.get("top_k", 4))
        rag_recall_k = int(cfg.get("recall_k", 8))
        rag_rrf_k = int(cfg.get("rrf_k", 60))
        rag_only_active = cfg.get("only_active", None)  # None 表示尊重模型传参；bool 时强制覆盖
        rag_use_rerank = bool(cfg.get("use_rerank", True))

        active_tools = (
            TOOLS_SCHEMA
            if enable_web
            else [t for t in TOOLS_SCHEMA if t["function"]["name"] == "local_policy_rag"]
        )

        started_all = time.perf_counter()
        system_prompt = SYSTEM_PROMPT_TEMPLATE.format(today=date.today().isoformat())
        messages: list[dict] = (
            [{"role": "system", "content": system_prompt}]
            + (history or [])
            + [{"role": "user", "content": question}]
        )
        tool_trace: list[dict] = []
        total_tokens = {"prompt": 0, "completion": 0}

        emit(
            {
                "type": "stage",
                "stage": "received",
                "message": "已接收问题并装载防幻觉 System Prompt",
                "tools": [t["function"]["name"] for t in active_tools],
                "config": {
                    "top_k": rag_top_k,
                    "recall_k": rag_recall_k,
                    "rrf_k": rag_rrf_k,
                    "only_active": rag_only_active,
                    "use_rerank": rag_use_rerank,
                    "max_steps": max_steps,
                    "temperature": temperature,
                    "enable_web_search": enable_web,
                },
            }
        )

        step_no = 0
        for round_idx in range(1, max_steps + 1):
            emit(
                {
                    "type": "stage",
                    "stage": "thinking",
                    "round": round_idx,
                    "message": f"第 {round_idx} 轮：大模型正在分析问题与已有证据…",
                }
            )
            llm_t0 = time.perf_counter()
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=active_tools,
                tool_choice="auto",
                temperature=temperature,
            )
            llm_ms = int((time.perf_counter() - llm_t0) * 1000)
            usage = getattr(resp, "usage", None)
            if usage:
                total_tokens["prompt"] += int(getattr(usage, "prompt_tokens", 0) or 0)
                total_tokens["completion"] += int(getattr(usage, "completion_tokens", 0) or 0)

            msg = resp.choices[0].message
            if not msg.tool_calls:
                answer = (msg.content or "").strip()
                total_ms = int((time.perf_counter() - started_all) * 1000)
                append_qa_log(question, answer, tool_trace)
                emit(
                    {
                        "type": "final",
                        "answer": answer,
                        "total_ms": total_ms,
                        "llm_ms": llm_ms,
                        "step_count": len(tool_trace),
                        "tokens": total_tokens,
                    }
                )
                return answer, tool_trace

            messages.append(
                {
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in msg.tool_calls
                    ],
                }
            )
            for tc in msg.tool_calls:
                step_no += 1
                tool_name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError as e:
                    args = {}
                    result = {"error": f"工具参数 JSON 解析失败：{e}"}
                    tool_ms = 0
                else:
                    emit(
                        {
                            "type": "tool_start",
                            "step": step_no,
                            "tool": tool_name,
                            "thought": (msg.content or "").strip(),
                            "args": args,
                        }
                    )
                    t0 = time.perf_counter()
                    if tool_name == "local_policy_rag":
                        effective_only_active = (
                            bool(rag_only_active)
                            if rag_only_active is not None
                            else bool(args.get("only_active", True))
                        )
                        try:
                            result = local_policy_rag(
                                query=args.get("query", question),
                                top_k=rag_top_k,
                                only_active=effective_only_active,
                                recall_k=rag_recall_k,
                                rrf_k=rag_rrf_k,
                                use_rerank=rag_use_rerank,
                            )
                        except Exception as e:
                            result = {"error": f"工具执行异常：{type(e).__name__}: {e}"}
                    elif tool_name in TOOL_HANDLERS:
                        try:
                            result = TOOL_HANDLERS[tool_name](args)
                        except Exception as e:
                            result = {"error": f"工具执行异常：{type(e).__name__}: {e}"}
                    else:
                        result = {"error": f"未知工具：{tool_name}"}
                    tool_ms = int((time.perf_counter() - t0) * 1000)

                trace_item = {
                    "step": step_no,
                    "tool": tool_name,
                    "args": args,
                    "latency_ms": tool_ms,
                    "result": result,
                }
                tool_trace.append(trace_item)
                emit({"type": "tool_result", **trace_item})
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )

        # 步数耗尽时再给一次不带工具的收尾汇总机会
        emit({"type": "stage", "stage": "summarizing", "message": "步数已达上限，正在汇总已有证据…"})
        messages.append(
            {
                "role": "user",
                "content": "（系统提示）工具调用步数已用完，请仅根据以上已获取的证据给出最终回答并注明信息来源，未查到的部分明确说明，切勿编造。",
            }
        )
        try:
            final_resp = self.client.chat.completions.create(
                model=self.model, messages=messages, temperature=temperature
            )
            fallback = (final_resp.choices[0].message.content or "").strip()
        except Exception as e:
            fallback = f"已达到最大推理步数，且收尾汇总失败：{type(e).__name__}: {e}"

        total_ms = int((time.perf_counter() - started_all) * 1000)
        append_qa_log(question, fallback, tool_trace)
        emit(
            {
                "type": "final",
                "answer": fallback,
                "total_ms": total_ms,
                "step_count": len(tool_trace),
                "tokens": total_tokens,
            }
        )
        return fallback, tool_trace
