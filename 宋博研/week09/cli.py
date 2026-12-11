"""命令行：python -m agent "问题"  /  python -m agent  (REPL)"""

import argparse
import json
import sys

from .config import Settings
from .mcp_client import DEEPWIKI_TOOLS, MCPClient, StubMCPClient
from .factory import DEEPWIKI_URL, build_agent


def _print_trace(trace):
    print(f"\n{'=' * 60}\n最终答复：\n{trace.final_answer}")
    print(f"\n[统计] 步数={len(trace.steps)} 工具调用={len(trace.tool_calls)} "
          f"状态={trace.stopped_reason} tokens={trace.usage}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m agent", description="ReAct agent（语义匹配 + DeepWiki）")
    p.add_argument("question", nargs="*", help="用户问题；省略则进入 REPL")
    p.add_argument("--verbose", "-v", action="store_true", help="打印 Thought/Action")
    p.add_argument("--steps", type=int, default=None, help="最大步数")
    p.add_argument("--trace", help="把轨迹写到指定 JSON 文件")
    p.add_argument("--stub", action="store_true", help="用离线桩代替 DeepWiki（不联网）")
    args = p.parse_args(argv)

    settings = Settings.load()
    if args.steps:
        settings.max_steps = args.steps

    mcp = StubMCPClient(tool_defs=DEEPWIKI_TOOLS) if args.stub else MCPClient(DEEPWIKI_URL)
    mcp.start()
    agent = build_agent(settings, mcp_client=mcp, verbose=args.verbose)

    def once(q):
        trace = agent.run(q)
        _print_trace(trace)
        if args.trace:
            trace.dump(args.trace)
        return trace

    try:
        if args.question:
            trace = once(" ".join(args.question))
            return 0 if trace.finished else 1
        print("输入问题，空行退出。", file=sys.stderr)
        while True:
            try:
                q = input("\n> ").strip()
            except EOFError:
                break
            if not q:
                break
            once(q)
    finally:
        mcp.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
