import argparse
import sys

from modes.function_call.runner import run


def main():
    parser = argparse.ArgumentParser(description="带联网搜索工具的 Agent")
    parser.add_argument("question", nargs="?", help="问题；不填进入交互模式")
    parser.add_argument(
        "--max-steps", type=int, default=4, help="最多执行多少次工具调用，默认 4"
    )
    args = parser.parse_args()
    if args.max_steps < 1:
        parser.error("--max-steps 必须大于 0")
    try:
        if args.question:
            print("\n[答案]", run(args.question, args.max_steps))
            return
        print("联网 Agent 已启动；输入 exit 退出。每个问题独立处理。")
        while True:
            try:
                question = input("\n你：").strip()
            except EOFError:
                break
            if question.lower() in {"exit", "quit", "退出"}:
                break
            if not question:
                continue
            try:
                print("\n[答案]", run(question, args.max_steps))
            except RuntimeError as exc:
                print(f"错误：{exc}", file=sys.stderr)
    except RuntimeError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        raise SystemExit(1)
    except KeyboardInterrupt:
        print("\n已退出。")


if __name__ == "__main__":
    main()
