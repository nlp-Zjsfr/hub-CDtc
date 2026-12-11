"""血缘工具的命令行入口。Agent 的 CLI 模式通过子进程调用它，也可以单独敲。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools import registry


def _emit(tool: str, args: dict) -> int:
    res = registry.dispatch(tool, args)
    sys.stdout.write(res.get("content") or "")
    sys.stdout.write("\n")
    if res.get("ok"):
        return 0
    kind = res.get("error_type") or "exec_error"
    sys.stderr.write(f"error_type={kind}\n")
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="lineage")
    sub = parser.add_subparsers(dest="cmd", required=True)

    flow = sub.add_parser("flow")
    flow.add_argument("--class", dest="class_name", required=True)
    flow.add_argument("--method", dest="method_name", default="")
    flow.add_argument("--variable", default="")

    extract = sub.add_parser("extract")
    extract.add_argument("--class", dest="class_name", default="")
    extract.add_argument("--method", dest="method_name", default="")
    extract.add_argument("--text", default="")

    embed = sub.add_parser("embed")
    embed.add_argument("--text", required=True)
    embed.add_argument("--top-k", dest="top_k", type=int, default=5)

    verify = sub.add_parser("verify")
    verify.add_argument("--left", required=True)
    verify.add_argument("--right", required=True)

    ns = parser.parse_args(argv)
    if ns.cmd == "flow":
        return _emit("joern_dataflow", {
            "class_name": ns.class_name,
            "method_name": ns.method_name,
            "variable": ns.variable,
        })
    if ns.cmd == "extract":
        return _emit("extract_code_entities", {
            "class_name": ns.class_name,
            "method_name": ns.method_name,
            "text": ns.text,
        })
    if ns.cmd == "embed":
        return _emit("semantic_embed", {"text": ns.text, "top_k": ns.top_k})
    if ns.cmd == "verify":
        return _emit("verify_dependency", {"left": ns.left, "right": ns.right})
    parser.error(f"未知子命令 {ns.cmd}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
