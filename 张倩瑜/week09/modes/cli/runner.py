"""CLI：模型只拿到 run_cli，命令在子进程里执行，子命令白名单之外一律拒绝。"""

from __future__ import annotations

import shlex
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TOOLCLI = PROJECT_ROOT / "modes" / "cli" / "toolcli.py"

sys.path.insert(0, str(PROJECT_ROOT))

from harness.react import Emit, run_agent

ALLOWED = {"flow", "extract", "embed", "verify"}

CLI_TOOL_SPEC = {
    "type": "function",
    "function": {
        "name": "run_cli",
        "description": (
            "在本地执行一条血缘工具命令。没有管道、重定向和其他 shell 语法。\n"
            "  flow --class <Class> [--method <方法>] [--variable <变量>]\n"
            "  extract --class <Class> [--method <方法>] [--text <一句英文>]\n"
            "  embed --text <英文描述> [--top-k 5]\n"
            "  verify --left <文本> --right <文本>\n"
            "flow 和按源码抽取都必须带 --class，一次一个 class。"
            "子进程每次都会重新加载模型，所以能用一次调用解决的不要拆成许多条。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "command": {
                    "type": "string",
                    "description": "不含解释器的命令，例如 flow --class BlackScholesPricer --method priceValue --variable spot",
                }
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
            return {
                "ok": False,
                "content": (
                    f"【工具·调用失败】CLI 模式只有 run_cli，收到 {tool_name}。\n"
                    "为什么：这个模式不暴露另外四个工具名。\n"
                    "下一步：改用 run_cli，command 以 flow、extract、embed 或 verify 开头。\n"
                    "注意：不要编造这个工具的输出。"
                ),
                "error_type": "exec_error",
                "latency_ms": 0,
            }
        raw = str(args.get("command") or "").strip()
        if not raw:
            return {
                "ok": False,
                "content": (
                    "【参数错误】run_cli 的 command 是空的。期望一条白名单子命令。\n"
                    "正确写法示例：flow --class BlackScholesPricer --method priceValue\n"
                    "下一步：补上 command 再调用。"
                ),
                "error_type": "exec_error",
                "latency_ms": 0,
            }
        try:
            argv = shlex.split(raw)
        except ValueError as e:
            return {
                "ok": False,
                "content": (
                    f"【参数错误】命令无法拆分：{e}。\n"
                    "正确写法示例：verify --left \"delta * spot\" --right \"valueAtRisk\"\n"
                    "下一步：去掉管道和未闭合的引号后再调用。"
                ),
                "error_type": "exec_error",
                "latency_ms": 0,
            }
        sub = argv[0] if argv else ""
        if sub not in ALLOWED:
            elapsed = int((time.perf_counter() - started) * 1000)
            return {
                "ok": False,
                "content": (
                    f"【工具·调用失败】命令被拒绝：`{sub}` 不在白名单。\n"
                    f"为什么：只允许 {', '.join(sorted(ALLOWED))}，避免任意命令。\n"
                    "下一步：改成这四个子命令之一。\n"
                    "注意：被拒绝不等于血缘不存在。"
                ),
                "error_type": "exec_error",
                "latency_ms": elapsed,
            }
        try:
            proc = subprocess.run(
                [sys.executable, str(TOOLCLI), *argv],
                capture_output=True, timeout=180, text=True, encoding="utf-8", errors="replace",
            )
        except subprocess.TimeoutExpired:
            elapsed = int((time.perf_counter() - started) * 1000)
            return {
                "ok": False,
                "content": (
                    "【数据流·超时】子进程 180 秒内没有结束。\n"
                    "为什么：第一次加载 checkpoint 或 Joern 解析超过了上限。\n"
                    "下一步：改用 function_call 模式，模型只加载一次；或缩小 class / 缩短文本。\n"
                    "注意：超时不是空结果，不要用别的 class 顶上。"
                ),
                "error_type": "timeout",
                "latency_ms": elapsed,
            }
        elapsed = int((time.perf_counter() - started) * 1000)
        out = (proc.stdout or "").strip()
        err = (proc.stderr or "").strip()
        if proc.returncode != 0:
            etype = "exec_error"
            if "error_type=empty" in err:
                etype = "empty"
            elif "error_type=timeout" in err:
                etype = "timeout"
            return {"ok": False, "content": out or err, "error_type": etype, "latency_ms": elapsed}
        return {"ok": True, "content": out, "error_type": None, "latency_ms": elapsed}


async def run(question: str, emit: Emit | None = None, max_steps: int = 8):
    return await run_agent(question, CliProvider(), max_steps=max_steps, emit=emit)
