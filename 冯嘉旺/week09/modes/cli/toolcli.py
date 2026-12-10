"""
命令行工具本体：把收益计算工具做成子命令。

这个文件可以**脱离 Agent 单独使用**，这一点很重要：
学生可以先用终端亲自敲一遍，确认工具真的能返回数据，再去看 Agent 怎么调它。
否则「工具」永远是个黑盒。
"""

import argparse
import sys
from pathlib import Path

# 允许直接 `python toolcli.py` 运行（此时没有包上下文，需要手动加路径）
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from tools import registry  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="toolcli",
        description="投研工具命令行。Agent 走 CLI 模式时，它拼的就是这里的命令。",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("investment-return", help="计算投资净盈亏和收益率")
    p.add_argument("--buy-price", type=float, required=True)
    p.add_argument("--sell-price", type=float, required=True)
    p.add_argument("--quantity", type=int, required=True)
    p.add_argument("--buy-fee", type=float, default=0)
    p.add_argument("--sell-fee", type=float, default=0)

    args = parser.parse_args()
    params = {k: v for k, v in vars(args).items() if k != "command"}

    impl_name = "calculate_investment_return"

    result = registry.dispatch(impl_name, params)
    print(result.get("content", ""))
    if not result.get("ok"):
        print(f"\n[失败] error_type={result.get('error_type')}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
