"""Week 12 主 Agent Harness 循环：大纲引导 → Skill 按需加载 → Subagent 协同委派 → 规范生成。"""

import json
import time
from typing import Callable

from openai import OpenAI

from config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_CHAT_MODEL
from harness.skill_loader import format_skills_prompt
from harness.subagents import format_subagents_prompt, run_subagent
from harness.tools import TOOL_HANDLERS, TOOLS_SCHEMA, append_study_log

Emit = Callable[[dict], None]


def _noop(_ev: dict) -> None:
    pass


BASE_SYSTEM_PROMPT = """你是一名基于个人复习知识库的智能学习助手（运行在 Week 12 · Skill + Subagent Harness 中）。

标准工作流程：
1. 若用户给出了新的本地复习文档路径，先调用 `ingest_local_path` 完成清洗、分块与大纲提炼。
2. 需要了解全局知识结构时，先调用 `get_knowledge_outline`。
3. {skills_section}
4. {subagents_section}
5. 严格基于本地笔记原文、Subagent 返回的证据包以及已加载的 Skill 规范来组织最终回复；严禁编造课件中未出现的数字或结论，末尾标明来源文件名与页码/章节。
"""


class StudySkillHarness:
    """支持 Skill 渐进式披露 + Subagent 委派协作的主 Agent 运行宿主。"""

    def __init__(
        self,
        max_steps: int = 8,
        enable_skills: bool = True,
        enable_subagents: bool = True,
    ):
        if not DEEPSEEK_API_KEY:
            raise ValueError("未检测到 DEEPSEEK_API_KEY，请在 .env 或环境变量中配置。")
        self.client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
        self.model = DEEPSEEK_CHAT_MODEL
        self.max_steps = max_steps
        self.enable_skills = enable_skills
        self.enable_subagents = enable_subagents

    def run(
        self,
        question: str,
        history: list[dict] | None = None,
        verbose: bool = True,
        emit: Emit | None = None,
    ) -> tuple[str, list[dict]]:
        emit = emit or _noop
        started_all = time.perf_counter()

        skills_section = (
            format_skills_prompt()
            if self.enable_skills
            else "（当前为 --no-skills 对照模式，不加载任何 Skill，仅按常规方式回答。）"
        )
        subagents_section = (
            format_subagents_prompt()
            if self.enable_subagents
            else "（当前为 --no-subagents 对照模式，不委派任何 Subagent，所有检索与生成由你亲自完成。）"
        )

        # 按开关动态裁剪暴露给大模型的工具清单
        tools = []
        for t in TOOLS_SCHEMA:
            tname = t["function"]["name"]
            if tname == "load_skill" and not self.enable_skills:
                continue
            if tname == "delegate_to_subagent" and not self.enable_subagents:
                continue
            tools.append(t)

        messages: list[dict] = (
            [
                {
                    "role": "system",
                    "content": BASE_SYSTEM_PROMPT.format(
                        skills_section=skills_section,
                        subagents_section=subagents_section,
                    ),
                }
            ]
            + (history or [])
            + [{"role": "user", "content": question}]
        )
        tool_trace: list[dict] = []
        total_tokens = {"prompt": 0, "completion": 0}
        emit(
            {
                "type": "stage",
                "stage": "start",
                "enable_skills": self.enable_skills,
                "enable_subagents": self.enable_subagents,
                "tools": [t["function"]["name"] for t in tools],
            }
        )

        step_no = 0
        for round_idx in range(1, self.max_steps + 1):
            emit({"type": "stage", "stage": "thinking", "round": round_idx})
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=tools,
                tool_choice="auto",
                temperature=0,
            )
            usage = getattr(resp, "usage", None)
            if usage:
                total_tokens["prompt"] += int(getattr(usage, "prompt_tokens", 0) or 0)
                total_tokens["completion"] += int(getattr(usage, "completion_tokens", 0) or 0)

            msg = resp.choices[0].message
            if not msg.tool_calls:
                answer = (msg.content or "").strip()
                append_study_log(question, answer, tool_trace)
                emit(
                    {
                        "type": "final",
                        "answer": answer,
                        "total_ms": int((time.perf_counter() - started_all) * 1000),
                        "step_count": len(tool_trace),
                        "tokens": total_tokens,
                    }
                )
                return answer, tool_trace

            # 必须把带 tool_calls 的 assistant 消息整条回填，再逐条追加 tool 结果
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
                name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError as e:
                    args, res, ms = {}, {"ok": False, "error": f"参数 JSON 解析失败：{e}"}, 0
                else:
                    emit({"type": "tool_start", "step": step_no, "tool": name, "args": args})
                    t0 = time.perf_counter()
                    if name == "delegate_to_subagent":
                        if not self.enable_subagents:
                            res = {"ok": False, "error": "当前已禁用 Subagent"}
                        else:
                            res = run_subagent(
                                agent_name=args.get("agent_name", ""),
                                task=args.get("task", ""),
                                context_hint=args.get("context_hint", ""),
                                tool_schemas=TOOLS_SCHEMA,
                                tool_handlers=TOOL_HANDLERS,
                                parent_step=step_no,
                                emit=emit,
                            )
                            # 累加 Subagent 消耗的 token 到总账单，方便成本观测
                            st = res.get("tokens") or {}
                            total_tokens["prompt"] += int(st.get("prompt", 0) or 0)
                            total_tokens["completion"] += int(st.get("completion", 0) or 0)
                    else:
                        handler = TOOL_HANDLERS.get(name)
                        res = handler(args) if handler else {"ok": False, "error": f"未知工具：{name}"}
                    ms = int((time.perf_counter() - t0) * 1000)

                if verbose:
                    extra = f" [sub_steps={res.get('sub_steps')}]" if name == "delegate_to_subagent" and isinstance(res, dict) else ""
                    print(f"  → [工具] {name}{extra}  入参={args}  ({ms}ms)")

                item = {"step": step_no, "tool": name, "args": args, "latency_ms": ms, "result": res}
                tool_trace.append(item)
                emit({"type": "tool_result", **item})
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": json.dumps(res, ensure_ascii=False),
                    }
                )

        # 步数耗尽时再给一次不带工具的收尾总结机会
        messages.append(
            {
                "role": "user",
                "content": "（系统提示）步数已用完，请直接根据以上大纲、检索笔记、Subagent 汇报与 Skill 规范输出最终回复。",
            }
        )
        final_resp = self.client.chat.completions.create(
            model=self.model, messages=messages, temperature=0
        )
        fallback = (final_resp.choices[0].message.content or "").strip()
        append_study_log(question, fallback, tool_trace)
        emit(
            {
                "type": "final",
                "answer": fallback,
                "total_ms": int((time.perf_counter() - started_all) * 1000),
                "step_count": len(tool_trace),
                "tokens": total_tokens,
            }
        )
        return fallback, tool_trace
