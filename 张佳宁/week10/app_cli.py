"""命令行交互入口：支持单问模式与多轮对话模式，实时打印本轮工具调用轨迹。"""

import argparse
import sys

from agent.runner import RepairFundAgent


def main() -> int:
    parser = argparse.ArgumentParser(description="天津市房屋维修资金联网 RAG Agent")
    parser.add_argument("question", nargs="?", default="", help="可选：单次提问内容；留空则进入多轮交互模式")
    parser.add_argument("--max-steps", type=int, default=5, help="单轮最大工具调用步数，默认 5")
    args = parser.parse_args()

    try:
        agent = RepairFundAgent(max_steps=args.max_steps)
    except ValueError as e:
        print(f"[配置错误] {e}")
        print("请先复制 .env.example 为 .env 并填入 DEEPSEEK_API_KEY，或执行：export DEEPSEEK_API_KEY=sk-xxxx")
        return 2

    if args.question:
        answer, trace = agent.ask(args.question)
        print(f"\n[本轮调用工具]：{[t['tool'] for t in trace]}")
        print(f"\n助手：\n{answer}\n")
        return 0

    history: list[dict] = []
    print("天津市房屋维修资金联网 RAG Agent 已启动（输入 exit / quit 退出）：\n")
    while True:
        try:
            q = input("你：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            break
        if not q:
            continue
        if q.lower() in ("exit", "quit"):
            break
        answer, trace = agent.ask(q, history=history)
        print(f"\n[本轮调用工具]：{[t['tool'] for t in trace]}")
        print(f"\n助手：\n{answer}\n" + "-" * 50)
        history.extend([{"role": "user", "content": q}, {"role": "assistant", "content": answer}])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
