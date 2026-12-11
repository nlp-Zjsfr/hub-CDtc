"""ReAct 主循环：Thought → Action → Observation，直到给出最终答复或预算耗尽。

消息格式按 Anthropic Messages API：
  - assistant 消息的 content 是 block 列表（text / thinking / tool_use），原样回传
  - 工具结果放在**同一条** user 消息的 tool_result 块里（并行调用必须一次给全）
"""

import json

from .llm import LLMError
from .prompts import LOOP_ABORT, REFUSAL_ANSWER, RETRY_HINT, SYSTEM_PROMPT
from .registry import ToolRegistry
from .trace import Action, Step, Trace

MAX_SAME_CALL = 2          # 完全相同 (tool,args) 的允许次数


class ReActAgent:
    def __init__(self, llm, registry: ToolRegistry, max_steps=8, verbose=False):
        self.llm = llm
        self.registry = registry
        self.max_steps = max_steps
        self.verbose = verbose

    # ---------- 主循环 ----------

    def run(self, user_input: str) -> Trace:
        trace = Trace(user_input=user_input)
        messages = [{"role": "user", "content": user_input}]
        seen = {}                                  # (tool, args) -> 次数
        tools = self.registry.anthropic_tools()

        for i in range(1, self.max_steps + 1):
            try:
                reply = self.llm.complete(messages, tools=tools, system=SYSTEM_PROMPT)
            except LLMError as e:
                trace.stopped_reason = "llm_error"
                trace.final_answer = f"模型调用失败，任务未完成：{e}"
                return trace

            step = Step(index=i, thought=reply["text"].strip(),
                        usage=reply["usage"], elapsed=reply["elapsed"])
            if self.verbose and step.thought:
                print(f"\n[Thought {i}] {step.thought}")

            # 安全分类器拦截：content 为空，不能当作正常答复
            if reply.get("stop_reason") == "refusal":
                trace.add_step(step)
                trace.stopped_reason = "refusal"
                trace.final_answer = REFUSAL_ANSWER
                return trace

            # 输出被截断：工具参数可能不完整，不执行，直接如实终止
            if reply.get("stop_reason") == "max_tokens":
                trace.add_step(step)
                trace.stopped_reason = "max_tokens"
                trace.final_answer = (
                    (reply["text"].strip() + "\n\n" if reply["text"].strip() else "")
                    + "（回复超出长度上限被截断，以上内容不完整。）"
                )
                return trace

            # 没有工具调用 = 终止
            if not reply["tool_calls"]:
                trace.add_step(step)
                trace.final_answer = reply["text"].strip()
                trace.finished = True
                trace.stopped_reason = "answer"
                return trace

            # 原样回传 assistant 内容（含 thinking 块），否则下一轮 API 会拒绝
            messages.append({"role": "assistant", "content": reply["content"]})

            results, abort, hints = [], None, []
            for tc in reply["tool_calls"]:
                args = tc["input"] if isinstance(tc["input"], dict) else {}
                action = Action(tool=tc["name"], arguments=args)

                key = (tc["name"], json.dumps(args, ensure_ascii=False, sort_keys=True))
                seen[key] = seen.get(key, 0) + 1
                action.repeat = seen[key]

                payload = self.registry.dispatch(tc["name"], args)
                action.ok = payload["ok"]
                action.error_code = payload.get("error_code")
                action.observation = self.registry.render(payload)

                if self.verbose:
                    flag = "ok" if payload["ok"] else payload.get("error_code", "error")
                    print(f"[Action {i}] {tc['name']}({json.dumps(args, ensure_ascii=False)[:160]}) -> {flag}")

                if seen[key] > MAX_SAME_CALL:
                    abort = abort or tc["name"]

                step.actions.append(action)
                results.append({
                    "type": "tool_result",
                    "tool_use_id": tc["id"],
                    "content": action.observation,
                    "is_error": not payload["ok"],
                })

                if seen[key] == MAX_SAME_CALL:
                    hints.append(RETRY_HINT.format(tool=tc["name"]))

            # 提示文本放在所有 tool_result 之后，避免把 tool_result 块隔开
            results += [{"type": "text", "text": h} for h in hints]

            # 所有 tool_result 必须在同一条 user 消息里
            messages.append({"role": "user", "content": results})
            trace.add_step(step)

            if abort:
                trace.stopped_reason = "loop"
                trace.final_answer = LOOP_ABORT.format(tool=abort)
                return trace

        trace.stopped_reason = "max_steps"
        trace.final_answer = (
            f"步数预算（{self.max_steps} 步）已用完，任务没有完成。"
            "以上是我已经查到的部分，没有查到的部分我不会猜测。"
        )
        return trace
