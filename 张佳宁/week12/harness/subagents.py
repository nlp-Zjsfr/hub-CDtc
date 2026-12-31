"""Week 12 核心新增：Subagent（子智能体）定义、注册表与隔离执行循环。

为什么主 Agent 需要 Subagent（三个核心工程价值）：
1. 上下文隔离（Context Isolation）：
   主 Agent 直接调 4 次 RAG 会把几千上万字原文全塞进主对话窗口；
   把多轮检索委派给 Subagent 后，中间过程全部消化在 Subagent 自己的 messages 里，
   主 Agent 只收回一份精炼、带引用出处的「结论包」，省 Token 且注意力更集中。
2. 职责专一与提示词聚焦（Role Specialization）：
   不同任务需要完全不同的思考方式（深挖检索 vs 出题解析 vs 事实审校），
   拆成独立 Subagent 后，每个人的 System Prompt 都很短、很聚焦，不会互相打架。
3. 最小权限工具集（Least Privilege）：
   Subagent 只能使用 allowed_tools 里白名单授权的只读工具，
   不能随意覆盖用户文件或无限递归调用其他 Subagent（防止死循环）。
"""

import json
import time
from dataclasses import dataclass
from typing import Callable

from openai import OpenAI

from config import DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_CHAT_MODEL

Emit = Callable[[dict], None]


def _noop(_ev: dict) -> None:
    pass


@dataclass(frozen=True)
class SubagentSpec:
    name: str
    role: str
    description: str
    system_prompt: str
    allowed_tools: tuple[str, ...]
    max_steps: int = 5


SUBAGENT_REGISTRY: dict[str, SubagentSpec] = {
    "research_subagent": SubagentSpec(
        name="research_subagent",
        role="知识库深挖研究员",
        description=(
            "专门负责在本地复习知识库中进行多轮、多角度深度检索与跨文档对比。"
            "适合「跨多周对比概念」「查清某原理的完整前因后果」「收集全面证据包」等需要多次检索的任务。"
        ),
        system_prompt=(
            "你是主 Agent 委派的「知识库深挖研究员（research_subagent）」。\n"
            "工作规范：\n"
            "1. 你拥有独立的上下文，请主动把复杂问题拆成 2~3 个不同角度的关键词（口语词 + 专业术语），多次调用 `search_review_notes` 查全查准。\n"
            "2. 如需确认知识分布，可先调用 `get_knowledge_outline`。\n"
            "3. 严禁编造课件中不存在的概念、公式或数字。\n"
            "4. 最终只返回一份结构化、精炼的「证据汇总包」给主 Agent，包含：\n"
            "   - 核心结论要点（分条列出）\n"
            "   - 关键细节/公式/对比\n"
            "   - 每条结论对应的来源（文件名 + 页码/章节）\n"
            "   - 若有未查到的部分，明确注明「知识库未覆盖」。"
        ),
        allowed_tools=("get_knowledge_outline", "search_review_notes"),
        max_steps=5,
    ),
    "quiz_subagent": SubagentSpec(
        name="quiz_subagent",
        role="自测出题与解析专家",
        description=(
            "专门负责基于本地复习资料设计高质量自测题（单选、简答、易错辨析），"
            "每道题附带参考答案与课件原文依据。适合用户要求「出题」「刷题」「检验掌握程度」时委派。"
        ),
        system_prompt=(
            "你是主 Agent 委派的「自测出题与解析专家（quiz_subagent）」。\n"
            "工作规范：\n"
            "1. 必须先调用 `search_review_notes` 检索对应主题的课件原文，确保每道题都有真实依据。\n"
            "2. 默认设计 3~5 道题（可根据任务要求调整），覆盖：基础概念辨析、核心原理理解、工程落地/易错点。\n"
            "3. 每道题必须给出：【题目】、【参考答案】、【出题依据（文件名 + 页码/章节）】。\n"
            "4. 语言精炼、直接可用，方便主 Agent 整合或按 Skill 模板排版。"
        ),
        allowed_tools=("get_knowledge_outline", "search_review_notes"),
        max_steps=4,
    ),
    "reviewer_subagent": SubagentSpec(
        name="reviewer_subagent",
        role="事实核验与查漏审校员",
        description=(
            "专门负责对照本地课件原文，对主 Agent 已起草的答案/复习提纲做事实核验、引用检查与考点查漏补缺。"
            "适合输出要求极高、需要二次把关准确性的场景。"
        ),
        system_prompt=(
            "你是主 Agent 委派的「事实核验与查漏审校员（reviewer_subagent）」。\n"
            "工作规范：\n"
            "1. 阅读主 Agent 传入的待审校内容或主题，主动调用 `search_review_notes` 抽查关键结论、公式和对比项。\n"
            "2. 严格区分「有课件原文支撑」「课件未提及/可能幻觉」「表述有误」三类问题。\n"
            "3. 返回简明的审校意见：\n"
            "   - 事实核验通过项\n"
            "   - 发现的错误或无依据表述（附正确原文依据）\n"
            "   - 建议补充的遗漏考点（附来源页码/章节）。"
        ),
        allowed_tools=("get_knowledge_outline", "search_review_notes"),
        max_steps=4,
    ),
}


def list_subagents() -> list[dict]:
    """返回所有可用 Subagent 的元信息（供前端展示与 API 查询）。"""
    return [
        {
            "name": spec.name,
            "role": spec.role,
            "description": spec.description,
            "allowed_tools": list(spec.allowed_tools),
            "max_steps": spec.max_steps,
        }
        for spec in SUBAGENT_REGISTRY.values()
    ]


def format_subagents_prompt() -> str:
    """只把 Subagent 的名称、角色和适用场景注入主 Agent 的 System Prompt。"""
    lines = [
        "当前已挂载的可用 Subagent（通过 `delegate_to_subagent` 工具委派）：",
        "原则：简单单点问题你自己查 `search_review_notes` 即可；复杂、需要多轮深挖、专项出题或二次审校的任务，主动委派给最合适的 Subagent！",
    ]
    for spec in SUBAGENT_REGISTRY.values():
        lines.append(f"- `{spec.name}`（{spec.role}）：{spec.description}")
    return "\n".join(lines)


def run_subagent(
    agent_name: str,
    task: str,
    context_hint: str = "",
    *,
    tool_schemas: list[dict],
    tool_handlers: dict[str, Callable[[dict], dict]],
    parent_step: int = 0,
    emit: Emit | None = None,
) -> dict:
    """
    在独立上下文（全新的 messages 列表）中运行指定 Subagent 的 Tool-Calling 循环。

    返回给主 Agent 的是一个精炼的字典，中间的检索原文不会污染主 Agent 上下文。
    """
    emit = emit or _noop
    spec = SUBAGENT_REGISTRY.get(agent_name)
    if spec is None:
        return {
            "ok": False,
            "agent_name": agent_name,
            "error": f"未找到名为 `{agent_name}` 的 Subagent。可用：{list(SUBAGENT_REGISTRY.keys())}",
        }

    started = time.perf_counter()
    # 只暴露白名单授权的只读工具（防止越权与无限递归委派）
    sub_schemas = [t for t in tool_schemas if t["function"]["name"] in spec.allowed_tools]
    user_content = f"【委派任务】\n{task.strip()}"
    if context_hint and context_hint.strip():
        user_content += f"\n\n【主 Agent 提供的背景补充】\n{context_hint.strip()}"

    # 🔑 核心：全新的 messages 列表，实现上下文隔离！
    sub_messages: list[dict] = [
        {"role": "system", "content": spec.system_prompt},
        {"role": "user", "content": user_content},
    ]

    emit(
        {
            "type": "subagent_start",
            "parent_step": parent_step,
            "agent_name": spec.name,
            "role": spec.role,
            "task": task,
            "allowed_tools": list(spec.allowed_tools),
        }
    )

    client = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=DEEPSEEK_BASE_URL)
    sub_trace: list[dict] = []
    sub_tokens = {"prompt": 0, "completion": 0}
    sub_step = 0
    final_summary = ""

    for _ in range(spec.max_steps):
        resp = client.chat.completions.create(
            model=DEEPSEEK_CHAT_MODEL,
            messages=sub_messages,
            tools=sub_schemas,
            tool_choice="auto",
            temperature=0,
        )
        usage = getattr(resp, "usage", None)
        if usage:
            sub_tokens["prompt"] += int(getattr(usage, "prompt_tokens", 0) or 0)
            sub_tokens["completion"] += int(getattr(usage, "completion_tokens", 0) or 0)

        msg = resp.choices[0].message
        if not msg.tool_calls:
            final_summary = (msg.content or "").strip()
            break

        sub_messages.append(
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
            sub_step += 1
            tname = tc.function.name
            try:
                targs = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError as e:
                targs, tres, tms = {}, {"ok": False, "error": f"参数 JSON 解析失败：{e}"}, 0
            else:
                if tname not in spec.allowed_tools:
                    tres, tms = {"ok": False, "error": f"Subagent 无权调用工具：{tname}"}, 0
                else:
                    emit(
                        {
                            "type": "subagent_tool_start",
                            "parent_step": parent_step,
                            "agent_name": spec.name,
                            "sub_step": sub_step,
                            "tool": tname,
                            "args": targs,
                        }
                    )
                    t0 = time.perf_counter()
                    handler = tool_handlers.get(tname)
                    tres = handler(targs) if handler else {"ok": False, "error": f"未知工具：{tname}"}
                    tms = int((time.perf_counter() - t0) * 1000)

            sub_item = {
                "sub_step": sub_step,
                "tool": tname,
                "args": targs,
                "latency_ms": tms,
                "hit_count": tres.get("hit_count") if isinstance(tres, dict) else None,
            }
            sub_trace.append(sub_item)
            emit(
                {
                    "type": "subagent_tool_result",
                    "parent_step": parent_step,
                    "agent_name": spec.name,
                    **sub_item,
                }
            )
            sub_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps(tres, ensure_ascii=False),
                }
            )

    if not final_summary:
        # Subagent 步数耗尽：强制收尾汇总，把已有证据带回给主 Agent
        sub_messages.append(
            {
                "role": "user",
                "content": "（系统提示）步数已用完，请直接基于以上已查到的内容，输出精炼的最终结果返回给主 Agent。",
            }
        )
        closing = client.chat.completions.create(
            model=DEEPSEEK_CHAT_MODEL, messages=sub_messages, temperature=0
        )
        final_summary = (closing.choices[0].message.content or "").strip()

    latency_ms = int((time.perf_counter() - started) * 1000)
    emit(
        {
            "type": "subagent_end",
            "parent_step": parent_step,
            "agent_name": spec.name,
            "role": spec.role,
            "sub_steps": len(sub_trace),
            "latency_ms": latency_ms,
            "tokens": sub_tokens,
            "summary_preview": final_summary[:260],
        }
    )
    return {
        "ok": True,
        "agent_name": spec.name,
        "role": spec.role,
        "sub_steps": len(sub_trace),
        "sub_trace": sub_trace,
        "latency_ms": latency_ms,
        "tokens": sub_tokens,
        "summary": final_summary,
    }
