"""
投研协作编排入口：一次「研究主管派发 subagent」的完整运行。

它本身不含研究方法——方法有两种来源：
  主 agent 的做事原则在下面的 SYSTEM；
  每个 subagent 的角色与口径在 .trae/agents/<名字>.md 的正文里。

这个脚本只做三件事：
  1. 把「可派发的 subagent」索引常驻进主 agent 的 system；
  2. 用 DispatchProvider 把「派发」接到取数工具之上，跑一次 harness.react 的循环；
  3. 落一份会话记录（含每个 subagent 的子轨迹），便于复盘与演示。

用法：
  python research.py                                   # 用示例问题跑一遍
  python research.py --question "评估宁德时代值不值得关注"
  python research.py --question "..." --verbose        # 打印每一步与嵌套的 subagent 过程
  python research.py --question "..." --output outputs/session.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import threading
from datetime import datetime
from pathlib import Path

from agents import registry as agent_registry
from agents.dispatch import DispatchProvider
from common import llm_client
from harness.react import run_agent
from tools.registry import ResearchToolProvider

ROOT = Path(__file__).resolve().parent

DEFAULT_QUESTION = (
    "请评估海康威视（002415）当前是否值得关注：从基本面、消息面、行情面各给一个判断，"
    "并特别指出主要风险。最后给一段综述，区分事实与判断。"
)

SYSTEM = """你是一家券商研究所的研究主管，带一个小团队做投研综述。

你可以把调研派发给团队里的专业分析师（见【可派发的 subagent】索引）：
每个分析师会拿到你写的 brief，自己查数据、自己得结论，只把结论回给你；
他们的中间过程不会占用你的上下文。

工作原则：
1. 拿到问题先判断要查哪几个面（基本面 / 消息面 / 行情面 / 风险），
   把**互不依赖**的调研在**同一条消息里一次性并行派发**（多个 dispatch_subagent），
   不要一个查完再查下一个。
2. brief 要写清楚：查谁、什么时间范围、要回答的具体问题、要什么形式的结论。
3. 收齐各分析师的结论后，由你综合成一段综述：给出依据，区分事实与判断，
   并明确哪些结论来自哪位分析师。
4. 只能依据分析师回报的结论作答，不要自己编数字；哪位没查到就如实说明。
5. 不做投资建议、不预测涨跌；用户问到时直接说明这超出能力边界。

今天是 {today}（{weekday}）。"""


def _printer(verbose: bool):
    """返回一个 emit 回调。verbose 时把主/子 agent 的每一步都打到屏幕上。

    子 agent 的事件带 agent 名与 depth，按层级缩进；并发派发时用锁保证整行不交错。
    """
    lock = threading.Lock()

    def emit(event: dict) -> None:
        et = event.get("type")
        # meta 与 verbose 无关：开头这段（模型 / 索引）一直要打。
        if et == "meta":
            print("=" * 66)
            print(f"模型：{event['model']}   主 agent 最多 {event['max_steps']} 步   "
                  f"subagent 窗口预算：{event['sub_budget']}")
            print(f"已注入的 subagent 索引（常驻主 agent system）：\n{event['agents_index']}")
            print("=" * 66)
            return
        if not verbose:
            return
        depth = event.get("depth", 0)
        who = event.get("agent")
        pad = "  " * depth
        tag = f"[{who}] " if who else ""
        with lock:
            if et == "subagent_start":
                print(f"{pad}┌─ 派发 → {who}（工具：{', '.join(event['tools'])}）")
                print(f"{pad}│  brief：{event['brief']}")
            elif et == "subagent_end":
                print(f"{pad}└─ {who} 回报（{event['ms']}ms）")
            elif et == "tool_start":
                args = json.dumps(event.get("args", {}), ensure_ascii=False)
                print(f"{pad}{tag}· 调用 {event['tool']}({args})")
            elif et == "step":
                obs = event["step"]["observation"].replace("\n", " ")
                flag = "" if event["step"]["ok"] else "  [失败]"
                print(f"{pad}{tag}  返回{flag}：{obs[:70]}{'…' if len(obs) > 70 else ''}")
            elif et == "compaction":
                print(f"{pad}{tag}· 触发压缩：{event['actions']}")

    return emit


def _agents_meta() -> list[dict]:
    """给前端用的结构化名册（去掉 Path 等不可 JSON 序列化的字段）。"""
    return [{"name": a["name"], "description": a["description"],
             "when_to_use": a["when_to_use"], "tools": a["tools"],
             "max_steps": a["max_steps"]} for a in agent_registry.list_agents()]


async def run(question: str, *, emit=None, max_steps: int = 6,
              sub_budget: int = 32_000) -> dict:
    """跑一次「研究主管派发 subagent」，返回会话记录。

    emit 是事件回调：CLI 传打印器，Web 端传「把事件写进 SSE」的回调——
    两个入口共用这一处编排，不再各写一遍。
    开头先发一条 meta，把模型、名册、预算告诉调用方（前端据此渲染名册）。
    """
    emit = emit or (lambda _e: None)
    base = ResearchToolProvider()
    index = agent_registry.index_block()
    system = SYSTEM.format(today=datetime.now().strftime("%Y-%m-%d"),
                           weekday="星期" + "一二三四五六日"[datetime.now().weekday()])

    emit({"type": "meta", "model": llm_client.get_model(), "max_steps": max_steps,
          "sub_budget": sub_budget, "agents_index": index, "agents": _agents_meta()})

    # 关键：把「派发」接到基础工具之上。emit 传进去，子 agent 的过程才能转发出去。
    provider = DispatchProvider(base, emit=emit, max_depth=1, sub_budget=sub_budget)

    traj = await run_agent(question, provider, max_steps=max_steps,
                           system_prompt=system, agents_index=index, emit=emit)

    usage = {"prompt": traj.total_tokens.get("prompt", 0),
             "completion": traj.total_tokens.get("completion", 0)}
    return {
        "model": llm_client.get_model(),
        "question": question,
        "usage_main": usage,
        "subagents_dispatched": [r["agent"] for r in traj.subagents],
        "trajectory": traj.to_dict(),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="研究主管派发 subagent 的投研协作演示（调用真实 LLM）")
    p.add_argument("--question", default=DEFAULT_QUESTION, help="研究问题")
    p.add_argument("--output", default=str(ROOT / "outputs" / "session.json"),
                   help="会话记录输出路径")
    p.add_argument("--max-steps", type=int, default=6, help="主 agent 最多工具步数，默认 6")
    p.add_argument("--sub-budget", type=int, default=32_000, help="每个 subagent 的上下文预算 token")
    p.add_argument("--model", default=None, help="覆盖 LLM_MODEL")
    p.add_argument("--verbose", action="store_true", help="打印每一步与嵌套的 subagent 过程")
    args = p.parse_args()

    if args.model:
        os.environ["LLM_MODEL"] = args.model

    try:
        session = asyncio.run(run(args.question, emit=_printer(args.verbose),
                                  max_steps=args.max_steps, sub_budget=args.sub_budget))
    except llm_client.LLMConfigError as e:
        print(f"[错误] {e}")
        sys.exit(2)

    traj = session["trajectory"]
    tools = [s["tool"] for s in traj["steps"]] or ["（无）"]
    print(f"\n【主 agent 工具】{tools}")
    print(f"【派发的分析师】{session['subagents_dispatched'] or ['（无）']}")
    print(f"【综述】\n{traj['final_answer']}")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(session, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n会话记录已写入：{out}")


if __name__ == "__main__":
    main()
