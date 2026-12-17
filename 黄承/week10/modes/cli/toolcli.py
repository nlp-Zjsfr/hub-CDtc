"""
命令行工具本体：把 registry 里的四个工具做成子命令。

这个文件可以**脱离 Agent 单独运行**，这一点很重要：
先用终端亲手敲一遍 `python toolcli.py search --q "..."`，确认工具真能返回数据，
再去看 Agent 怎么调它——否则「工具」永远是个黑盒。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from tools import registry  # noqa: E402

# 子命令名 → 工具名；命令行用短名便于手敲，内部仍映射到统一工具名。
SUBCOMMAND_TO_TOOL = {
    "search": "web_search",
    "fetch": "fetch_page",
    "time": "get_current_time",
    "calc": "calculate",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="toolcli",
        description="联网调研工具命令行。Agent 走 CLI 模式时，拼的就是这里的命令。",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("search", help="联网搜索")
    p.add_argument("--q", required=True, help="搜索关键词")
    p.add_argument("--top-k", type=int, default=5, dest="top_k")
    p.add_argument("--engine", default="auto")

    p = sub.add_parser("fetch", help="抓取网页正文")
    p.add_argument("--url", required=True)
    p.add_argument("--max-chars", type=int, default=4000, dest="max_chars")

    p = sub.add_parser("time", help="当前时间")
    p.add_argument("--tz", default="Asia/Shanghai", dest="timezone_name")

    p = sub.add_parser("calc", help="表达式计算")
    p.add_argument("--expr", required=True, dest="expression")

    return parser


def main() -> int:
    args = build_parser().parse_args()
    tool = SUBCOMMAND_TO_TOOL[args.command]
    params = {k: v for k, v in vars(args).items() if k != "command"}

    result = registry.dispatch(tool, params)
    print(result.get("content", ""))
    if not result.get("ok"):
        print(f"\n[失败] error_type={result.get('error_type')}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
