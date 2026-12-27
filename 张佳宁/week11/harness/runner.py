"""Skill-Aware Harness 主循环：大纲引导 → 按需加载 Skill → 本地 RAG 精准检索 → 规范生成。"""

import json
import time
from typing import Callable

from openai import OpenAI

from config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_CHAT_MODEL
from harness.skill_loader import format_skills_prompt
from harness.tools import TOOL_HANDLERS, TOOLS_SCHEMA, append_study_log

Emit = Callable[[dict], None]


def _noop(_ev: dict) -> None:
    pass

BASE_SYSTEM_PROMPT = """你是一名基于个人复习知识库的智能学习助手（运行在 Skill-Aware Harness 中）。

标准工作流程：
1. 若用户给出了新的本地复习文档路径，先调用 `ingest_local_path` 完成清洗、分块与大纲提炼。
2. 生成任何复习内容前，先调用 `get_knowledge_outline` 掌握全局知识结构；需要具体概念、公式或细节时，调用 `search_review_notes` 检索本地笔记原文，绝不凭空编造笔记中不存在的内容。
3. {skills_section}
4. 一旦调用了 `load_skill`，必须严格遵守该 Skill 的步骤、约束与输出模板来组织最终回复，并在末尾标明引用的笔记文件名与章节。
"""


class StudySkillHarness:
    def __init__(self, max_steps: int = 8, enable_skills: bool = True):
        if not DEEPSEEK_API_KEY:
            raise ValueError("未检测到 DEEPSEEK_API_KEY，请在 .env 或环境变量中配置。")
        self.client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
        self.model = DEEPSEEK_CHAT_MODEL
        self.max_steps = max_steps
        self.enable_skills = enable_skills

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
        tools = (
            TOOLS_SCHEMA
            if self.enable_skills
            else [t for t in TOOLS_SCHEMA if t["function"]["name"] != "load_skill"]
        )

        messages: list[dict] = (
            [{"role": "system", "content": BASE_SYSTEM_PROMPT.format(skills_section=skills_section)}]
            + (history or [])
            + [{"role": "user", "content": question}]
        )
        tool_trace: list[dict] = []
        total_tokens = {"prompt": 0, "completion": 0}
        emit({"type": "stage", "stage": "start", "enable_skills": self.enable_skills})

        step_no = 0
        for round_idx in range(1, self.max_steps + 1):
            emit({"type": "stage", "stage": "thinking", "round": round_idx})
            resp = self.client.chat.completions.create(
                model=self.model, messages=messages, tools=tools, tool_choice="auto", temperature=0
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

            messages.append(
                {
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.function.name, "arguments": tc.function.arguments},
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
                    handler = TOOL_HANDLERS.get(name)
                    res = handler(args) if handler else {"ok": False, "error": f"未知工具：{name}"}
                    ms = int((time.perf_counter() - t0) * 1000)

                if verbose:
                    print(f"  → [工具] {name}  入参={args}  ({ms}ms)")
                item = {"step": step_no, "tool": name, "args": args, "latency_ms": ms, "result": res}
                tool_trace.append(item)
                emit({"type": "tool_result", **item})
                messages.append(
                    {"role": "tool", "tool_call_id": tc.id, "content": json.dumps(res, ensure_ascii=False)}
                )

        messages.append({"role": "user", "content": "（系统提示）步数已用完，请直接根据以上大纲、检索笔记与 Skill 规范输出最终回复。"})
        final_resp = self.client.chat.completions.create(model=self.model, messages=messages, temperature=0)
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
