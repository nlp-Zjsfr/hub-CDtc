"""
CLI 模式：只给模型一个工具 `run_cli(command)`，让它自己拼命令行。

这个模式的教学价值不是「多一种接法」，而是暴露两件事：

1. schema 帮不上忙了。Function Call 下参数结构由 schema 约束，
   这里模型输出的是一整条命令字符串，顺序错、参数名错、子命令错全靠它自己，
   失败形态从「参数类型不对」变成「命令不存在 / 参数不匹配」。
2. 安全边界必须自己划。命令字符串一旦进 shell 就是任意代码执行，
   所以这里做两道限制：**子命令白名单** + **不使用 shell=True**（挡住管道与重定向）。

真实项目里工具常常是独立可执行程序，所以这里用子进程而不是直接调函数。
"""

from __future__ import annotations

import shlex
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
TOOLCLI = PROJECT_ROOT / "modes" / "cli" / "toolcli.py"

sys.path.insert(0, str(PROJECT_ROOT))

from harness.agent import Emit, run_agent  # noqa: E402

# 白名单：不在表里的子命令一律拒绝，不进入子进程。
ALLOWED_SUBCOMMANDS = {"search", "fetch", "time", "calc"}

CLI_TOOL_SPEC = {
    "type": "function",
    "function": {
        "name": "run_cli",
        "description": (
            "执行一条联网调研工具命令并返回其输出。可用子命令：\n"
            "  search --q <关键词> [--top-k N] [--engine auto|bing|duckduckgo|tavily]   联网搜索\n"
            "  fetch  --url <网址> [--max-chars N]                                      抓网页正文\n"
            "  time   [--tz <时区名>]                                                   当前时间\n"
            "  calc   --expr <算式>                                                      表达式计算\n"
            "只支持以上子命令；不支持管道、重定向、&& 等任何 shell 语法。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "完整命令（不含可执行文件名），如 search --q DeepSeek V4 发布时间",
                },
            },
            "required": ["command"],
        },
    },
}


class CliProvider:
    name = "cli"

    def openai_tools(self) -> list[dict]:
        return [CLI_TOOL_SPEC]

    async def call(self, tool_name: str, args: dict) -> dict:
        started = time.perf_counter()

        if tool_name != "run_cli":
            return {"ok": False, "content": f"CLI 模式只提供 run_cli，收到 {tool_name}",
                    "error_type": "exec_error", "latency_ms": 0}

        raw = (args.get("command") or "").strip()
        if not raw:
            return {"ok": False, "content": "command 不能为空",
                    "error_type": "exec_error", "latency_ms": 0}

        try:
            argv = shlex.split(raw)
        except ValueError as exc:
            return {"ok": False, "content": f"命令解析失败：{exc}",
                    "error_type": "exec_error", "latency_ms": 0}

        sub = argv[0] if argv else ""
        if sub not in ALLOWED_SUBCOMMANDS:
            elapsed = int((time.perf_counter() - started) * 1000)
            return {
                "ok": False, "error_type": "exec_error", "latency_ms": elapsed,
                "content": (f"命令被拒绝：`{sub}` 不在白名单内。"
                            f"可用子命令：{', '.join(sorted(ALLOWED_SUBCOMMANDS))}。"),
            }

        try:
            proc = subprocess.run(
                [sys.executable, str(TOOLCLI), *argv],
                capture_output=True, timeout=45, text=True,
                encoding="utf-8", errors="replace",
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "content": "命令执行超时（45 秒）",
                    "error_type": "timeout",
                    "latency_ms": int((time.perf_counter() - started) * 1000)}

        elapsed = int((time.perf_counter() - started) * 1000)
        out = (proc.stdout or "").strip()
        err = (proc.stderr or "").strip()

        if proc.returncode != 0:
            # toolcli 约定：业务失败写 stderr 并带 error_type=...
            etype = "exec_error"
            if "error_type=empty" in err:
                etype = "empty"
            elif "error_type=timeout" in err:
                etype = "timeout"
            return {"ok": False, "content": out or err, "error_type": etype, "latency_ms": elapsed}

        return {"ok": True, "content": out, "error_type": None, "latency_ms": elapsed}


async def run(question: str, emit: Emit | None = None, max_steps: int = 8):
    return await run_agent(question, CliProvider(), max_steps=max_steps, emit=emit)
