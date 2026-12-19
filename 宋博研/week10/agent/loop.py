"""ReAct 循环：把问题交给 Claude Sonnet，模型决定调工具还是作答。"""
import time
from dataclasses import asdict, dataclass, field

from . import config, llm, tools

SYSTEM_PROMPT = """你是一个可以联网的助手，可以使用两个工具：
- web_search：联网搜索网页，返回标题、链接、摘要；
- read_page：读取一个网页的正文。

工作原则：
1. 需要最新信息、具体事实或你不确定的知识时，先调用 web_search，再根据结果回答。
2. 需要细节时，用 read_page 读取搜索结果里的链接。
3. 回答时注明依据的来源链接；查不到就如实说查不到，不要编造。
4. 最多进行 {max_steps} 轮工具调用，请用尽量少的步骤解决问题。"""


@dataclass
class Step:
    step: int
    tool: str
    args: dict
    observation: str
    ok: bool
    latency_ms: int


@dataclass
class Trajectory:
    question: str
    model: str
    steps: list = field(default_factory=list)
    final_answer: str = ""
    total_ms: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def _text_of(resp) -> str:
    """把模型返回的 content 块里的 text 拼起来。"""
    return "".join(
        getattr(b, "text", "") for b in getattr(resp, "content", [])
        if getattr(b, "type", "") == "text"
    ).strip()


def run_agent(question: str, max_steps: int = 8, client=None, model: str | None = None) -> Trajectory:
    """跑一次完整的 Agent 问答，返回轨迹。"""
    client = client or llm.get_client()
    model = model or config.get_model()
    started = time.perf_counter()
    traj = Trajectory(question=question, model=model)
    messages = [{"role": "user", "content": question}]
    system = SYSTEM_PROMPT.format(max_steps=max_steps)

    for _ in range(max_steps):
        resp = client.messages.create(
            model=model,
            max_tokens=1024,
            system=system,
            tools=tools.TOOLS,
            messages=messages,
        )
        if resp.stop_reason != "tool_use":
            traj.final_answer = _text_of(resp)
            traj.total_ms = int((time.perf_counter() - started) * 1000)
            return traj

        # 先回填 assistant 消息（含 tool_use 块），再逐条追加 tool_result
        messages.append({"role": "assistant", "content": resp.content})
        tool_results = []
        for block in resp.content:
            if getattr(block, "type", "") != "tool_use":
                continue
            res = tools.dispatch(block.name, block.input or {})
            traj.steps.append(Step(
                step=len(traj.steps) + 1,
                tool=block.name,
                args=dict(block.input or {}),
                observation=res["content"],
                ok=res["ok"],
                latency_ms=res["latency_ms"],
            ))
            tool_results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": res["content"],
                "is_error": not res["ok"],
            })
        messages.append({"role": "user", "content": tool_results})

    # 轮数用完：不带工具再问一次，让它根据已有观察作答
    resp = client.messages.create(
        model=model,
        max_tokens=1024,
        system=system,
        messages=messages + [{
            "role": "user",
            "content": "（系统提示）工具调用轮数已用完，请只根据上面已拿到的信息回答；拿不到的部分如实说拿不到。",
        }],
    )
    traj.final_answer = _text_of(resp)
    traj.total_ms = int((time.perf_counter() - started) * 1000)
    return traj
