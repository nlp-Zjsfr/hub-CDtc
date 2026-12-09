#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
react_agent.py —— 简易 ReAct Agent Harness（DeepSeek + 两个工具）
==================================================================

这个文件实现一个最小但完整的 ReAct 循环：

    Thought（大模型思考）
        ↓
    Action（调用工具）
        ↓
    Observation（工具结果回填）
        ↓
    ... 循环直到 Final Answer

两个工具分别演示两种不同的接入方式
----------------------------------
  工具 1：文本去重 / 相似度判断（CLI 模式）
      实现在 ../tools/text_similarity_cli.py。
      agent 不 import 它，而是用 subprocess 启动一个 Python 进程，
      把 --s1/--s2/--method/--json 传进去，再解析 stdout 的 JSON。
      这样工具可以独立运行、独立升级，也方便换成任何语言写的 CLI。

  工具 2：算术计算器（Function Calling 模式）
      实现在 ../tools/calculator.py，暴露 CALCULATOR_TOOL（JSON Schema）
      和 calculate()。agent 把 schema 放进请求的 tools=[...] 里，
      由 DeepSeek 原生返回 tool_calls，agent 执行后把结果作为
      role=tool 的消息回填。

模型与密钥
----------
  * 模型：默认读 DEEPSEEK_MODEL_FLASH（deepseek-flash），可用 --model 覆盖。
  * 地址：默认读 DEEPSEEK_BASE_URL，缺省 https://api.deepseek.com。
  * 密钥：优先 --api-key，其次环境变量 DEEPSEEK_API_KEY；
          Windows 下如果当前终端没有继承新设置的环境变量，会回退读取
          用户级环境变量（注册表 HKCU\\Environment）。

用法
----
  python react_agent.py
  python react_agent.py "判断‘什么时候还款’和‘什么时候能进行还款’是否相似，并计算 (23*7+5)/2"
  python react_agent.py --task "..." --verbose
  python react_agent.py --task "..." --model deepseek-v4-pro --max-steps 10
  python react_agent.py --task "..." --save-trace trace.json

  --verbose 会打印每一步的原始模型输出、工具命令、Observation 全文和耗时；
  不加 --verbose 时只打印精简的 ReAct 轨迹。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

sys.dont_write_bytecode = True  # 不往 tools/ 里写 __pycache__

# ============================================================================
# 0. 路径与默认配置
# ============================================================================

AGENT_DIR = Path(__file__).resolve().parent
TOOLS_DIR = AGENT_DIR.parent / "tools"
SIMILARITY_CLI = TOOLS_DIR / "text_similarity_cli.py"
CALCULATOR_FILE = TOOLS_DIR / "calculator.py"

DEFAULT_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-flash"
DEFAULT_TASK = (
    "请先判断“什么时候还款”和“什么时候能进行还款”是否相似；"
    "如果相似，再计算 (23*7+5)/2 并告诉我结果。"
)

# ============================================================================
# 1. 系统提示词：定义 ReAct 协议与两个工具
# ============================================================================

SYSTEM_PROMPT = """你是一个 ReAct 智能体（Reason + Act），通过「思考 → 行动 → 观察」的循环完成任务。你可以使用两个工具。

【工具 1：text_similarity（CLI 模式）】
作用：判断两句话是否语义相似 / 是否重复，用于文本去重。
可选 method：crossencoder（最准，默认，约 10 秒）、biencoder、biencoder_triplet、bm25（快速词面）、tfidf、edit、llm、all。
注意：text_similarity 不是原生函数，禁止发起名为 text_similarity 的 tool_call；必须使用下面的 Action 文本协议。
调用格式必须严格写成下面两行（Action Input 必须是单行合法 JSON）：
Action: text_similarity
Action Input: {"sentence1": "第一句", "sentence2": "第二句", "method": "crossencoder"}
该工具由外部 CLI 子进程执行，结果会以 Observation 返回。返回 JSON 里的 similar=true/false 是最终判定，score 是相似度，threshold 是判定阈值。

【工具 2：calculate（Function Calling 模式）】
作用：用 Python eval 做算术运算，支持 + - * / // % **、括号，以及 sqrt/log/round/pi 等。
这个工具通过原生 function calling 调用：直接发起 calculate 函数调用，参数为 {"expression": "算术表达式"}。
不要写 Action: calculate，也不要自己心算。

【规则】
1. 每轮只做一件事：输出一个 Action，或发起一个 calculate 函数调用；不要同时做两件事。
2. 需要判断句子相似性 / 去重时，必须调用 text_similarity，不能凭感觉直接回答。
3. 需要算术时，必须调用 calculate，不能心算。
4. 工具接入方式不能混：text_similarity 一律用 Action 文本协议；calculate 一律用原生 function calling。不要发起 text_similarity 的 tool_call，也不要把 calculate 写成 Action。
5. 收到 Observation 或 tool 结果后，再决定下一步；不要编造工具输出。
6. 信息足够后，输出最终答案，格式：
Thought: <一句话总结>
Final Answer: <给用户的中文最终答案>
7. 如果任务存在先后依赖（例如「先判断是否相似，只有相似才计算」），必须先拿到前一个工具的结果，再决定是否执行下一步；不要提前执行后续动作，也不要把没执行的条件当成已满足。

【格式示例】
Thought: 先判断两句话是否重复。
Action: text_similarity
Action Input: {"sentence1": "怎么改卡还款", "sentence2": "怎样变更还款卡", "method": "crossencoder"}

（拿到 Observation 后，如果还要算数，就发起 calculate 函数调用；否则输出 Final Answer。）
"""

# ============================================================================
# 2. 环境变量 / 配置
# ============================================================================

def env_or_registry(name: str) -> str:
    """先读环境变量；Windows 下回退到用户级环境变量。"""
    value = os.environ.get(name, "").strip()
    if value or os.name != "nt":
        return value
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
            return str(winreg.QueryValueEx(key, name)[0]).strip()
    except (OSError, ImportError):
        return ""


def force_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


class AgentError(RuntimeError):
    """agent 可预期错误：缺 key、缺工具文件、模型调用失败等。"""


def load_calculator_module():
    """按文件路径加载 ../tools/calculator.py（不依赖 sys.path）。"""
    if not CALCULATOR_FILE.exists():
        raise AgentError(f"找不到计算器工具：{CALCULATOR_FILE}")
    spec = importlib.util.spec_from_file_location("hw_calculator", CALCULATOR_FILE)
    if spec is None or spec.loader is None:  # pragma: no cover
        raise AgentError(f"无法加载计算器工具：{CALCULATOR_FILE}")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as exc:  # 语法错误 / 依赖缺失等
        raise AgentError(f"加载计算器工具失败：{type(exc).__name__}: {exc}") from exc
    return module


# ============================================================================
# 3. 工具执行层
# ============================================================================

def _parse_cli_json(stdout: str) -> dict | None:
    """从 CLI 的 stdout 里解析 JSON（容忍警告/日志混在前后）。"""
    stdout = stdout.strip()
    if not stdout:
        return None
    try:
        payload = json.loads(stdout)
        return payload if isinstance(payload, dict) else None
    except json.JSONDecodeError:
        pass
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                payload = json.loads(line)
                if isinstance(payload, dict):
                    return payload
            except json.JSONDecodeError:
                continue
    start, end = stdout.find("{"), stdout.rfind("}")
    if 0 <= start < end:
        try:
            payload = json.loads(stdout[start:end + 1])
            if isinstance(payload, dict):
                return payload
        except json.JSONDecodeError:
            pass
    return None


@dataclass
class ToolRuntime:
    """真正执行两个工具的地方。"""

    calculator: object
    similarity_timeout: int = 300
    verbose: bool = False
    # 传给 CLI 子进程的 DeepSeek 配置（--method llm 时会用到）
    api_key: str = ""
    base_url: str = ""
    llm_model: str = ""
    # Web 前端选择的相似度方法；auto 表示尊重模型自己的选择
    forced_method: str = "auto"

    def run_similarity(self, payload: dict) -> dict:
        """工具 1：以 CLI 子进程方式调用 text_similarity_cli.py。"""
        if not isinstance(payload, dict):
            return {"ok": False, "tool": "text_similarity",
                    "error": "Action Input 必须是 JSON 对象"}
        sentence1 = payload.get("sentence1") or payload.get("s1") or ""
        sentence2 = payload.get("sentence2") or payload.get("s2") or ""
        method = str(payload.get("method") or "auto").strip().lower().replace("-", "_")
        if self.forced_method and self.forced_method != "auto":
            method = self.forced_method
        if not str(sentence1).strip() or not str(sentence2).strip():
            return {"ok": False, "tool": "text_similarity",
                    "error": "sentence1 和 sentence2 都不能为空"}

        if not SIMILARITY_CLI.exists():
            return {"ok": False, "tool": "text_similarity",
                    "error": f"找不到 CLI 工具：{SIMILARITY_CLI}"}

        command = [
            sys.executable, str(SIMILARITY_CLI),
            "--s1", str(sentence1), "--s2", str(sentence2),
            "--method", method, "--json",
        ]
        threshold = payload.get("threshold")
        if threshold is not None:
            command += ["--threshold", str(threshold)]
        if payload.get("profile"):
            command += ["--profile", str(payload["profile"])]

        started = time.time()
        child_env = os.environ.copy()
        if self.api_key:
            child_env["DEEPSEEK_API_KEY"] = self.api_key
        if self.base_url:
            child_env["DEEPSEEK_BASE_URL"] = self.base_url
        if self.llm_model:
            child_env["DEEPSEEK_MODEL_FLASH"] = self.llm_model
        try:
            completed = subprocess.run(
                command,
                cwd=str(TOOLS_DIR),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.similarity_timeout,
                env=child_env,
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "tool": "text_similarity",
                    "error": f"CLI 超时（>{self.similarity_timeout}s）"}
        except OSError as exc:
            return {"ok": False, "tool": "text_similarity",
                    "error": f"启动 CLI 失败：{exc}"}

        elapsed = time.time() - started
        result = _parse_cli_json(completed.stdout)
        if result is None:
            return {
                "ok": False,
                "tool": "text_similarity",
                "error": "CLI 没有返回合法 JSON",
                "exit_code": completed.returncode,
                "stdout_tail": completed.stdout[-800:],
                "stderr_tail": completed.stderr[-800:],
                "elapsed_s": round(elapsed, 2),
            }
        result.setdefault("ok", completed.returncode == 0)
        result["exit_code"] = completed.returncode
        result["elapsed_s"] = round(elapsed, 2)
        result.setdefault("transport", "cli")
        result.setdefault("cli_command", subprocess.list2cmdline(command))
        if completed.returncode != 0 and result.get("ok"):
            result["ok"] = False
            result.setdefault("error", "CLI 退出码非 0")
        if self.verbose and completed.stderr.strip():
            result["stderr_tail"] = completed.stderr[-500:]
        return result

    def run_calculator(self, expression: str) -> dict:
        """工具 2：直接调用 calculator.calculate()（Function Calling 的执行端）。"""
        started = time.time()
        try:
            result = self.calculator.calculate(str(expression))
        except Exception as exc:  # 理论上 calculate 不抛，兜底
            return {"ok": False, "tool": "calculate",
                    "expression": expression,
                    "error": f"{type(exc).__name__}: {exc}"}
        result["elapsed_s"] = round(time.time() - started, 6)
        result.setdefault("transport", "function_calling")
        return result


# ============================================================================
# 4. ReAct 文本协议解析
# ============================================================================

_ACTION_RE = re.compile(r"Action\s*[:：]\s*([A-Za-z_][\w\-]*)", re.IGNORECASE)
_ACTION_INPUT_RE = re.compile(r"Action\s*Input\s*[:：]\s*", re.IGNORECASE)
_FINAL_RE = re.compile(r"Final\s*Answer\s*[:：]\s*(.*)", re.IGNORECASE | re.DOTALL)


def _extract_json_object(text: str) -> dict | None:
    """截取文本里的第一个 JSON 对象（容忍 ```json 包裹、前后废话）。"""
    start = text.find("{")
    while start >= 0:
        depth, in_string, escaped = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
            else:
                if ch == '"':
                    in_string = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        try:
                            return json.loads(text[start:i + 1])
                        except json.JSONDecodeError:
                            break
        start = text.find("{", start + 1)
    return None


@dataclass
class Action:
    name: str
    payload: dict
    raw: str


@dataclass
class FinalAnswer:
    text: str


def parse_model_output(text: str) -> Action | FinalAnswer | None:
    """
    解析模型输出，优先级：
      1. 同时出现 Action 和 Final Answer 时，以先出现的为准；
      2. Action + Action Input；
      3. 兜底：{"tool": "text_similarity", "args": {...}} 形式的 JSON；
      4. Final Answer。
    """
    text = (text or "").strip()
    if not text:
        return None

    action_match = _ACTION_RE.search(text)
    final_match = _FINAL_RE.search(text)

    if action_match and final_match:
        if action_match.start() < final_match.start():
            final_match = None
        else:
            action_match = None

    if action_match:
        name = action_match.group(1)
        rest = text[action_match.end():]
        input_match = _ACTION_INPUT_RE.search(rest)
        if input_match:
            raw_input = rest[input_match.end():]
            payload = _extract_json_object(raw_input)
            if payload is None:
                return Action(name, {"__parse_error__": "Action Input 不是合法 JSON",
                                     "__raw__": raw_input[:500]}, text)
            return Action(name, payload, text)
        # 没有 Action Input：如果整段文本里有 JSON 对象，也尝试用
        payload = _extract_json_object(rest) or {}
        return Action(name, payload, text)

    if final_match:
        return FinalAnswer(final_match.group(1).strip())

    # 兜底：模型可能直接输出 {"tool": "...", "args": {...}}
    candidate = _extract_json_object(text)
    if isinstance(candidate, dict) and "tool" in candidate:
        args = candidate.get("args") or candidate.get("arguments") or {}
        if not isinstance(args, dict):
            args = {"expression": args}
        return Action(str(candidate["tool"]), args, text)

    return None


def extract_final(text: str) -> str | None:
    match = _FINAL_RE.search(text or "")
    return match.group(1).strip() if match else None


# ============================================================================
# 5. DeepSeek 客户端
# ============================================================================

class DeepSeekClient:
    """薄封装 OpenAI SDK：重试、关闭 thinking、原生 function calling。"""

    def __init__(self, api_key: str, base_url: str, model: str,
                 temperature: float = 0.0, max_tokens: int = 1500,
                 enable_thinking: bool = False, timeout: int = 120,
                 max_retries: int = 3):
        if not api_key:
            raise AgentError(
                "没有 DeepSeek API key。请设置环境变量 DEEPSEEK_API_KEY，"
                "或用 --api-key 传入。"
            )
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover
            raise AgentError("缺少 openai 包，请先执行：pip install openai") from exc

        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)
        self.model = model
        self.base_url = base_url
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.enable_thinking = enable_thinking
        self.max_retries = max(1, max_retries)

    def chat(self, messages: list[dict], tools: list[dict] | None = None):
        kwargs = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        if not self.enable_thinking:
            kwargs["extra_body"] = {"thinking": {"type": "disabled"}}

        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                return self.client.chat.completions.create(**kwargs)
            except Exception as exc:
                last_error = exc
                message = str(exc)
                # 某些兼容端点不支持 thinking 参数：去掉后重试
                if "thinking" in message.lower() and "extra_body" in kwargs:
                    kwargs.pop("extra_body", None)
                    continue
                if attempt == self.max_retries - 1:
                    break
                time.sleep(1.5 * (2 ** attempt))
        raise AgentError(f"DeepSeek 调用失败：{type(last_error).__name__}: {last_error}")


# ============================================================================
# 6. ReAct 循环
# ============================================================================

@dataclass
class TraceEvent:
    step: int
    kind: str          # model / action / observation / final / error
    summary: str
    detail: dict = field(default_factory=dict)
    elapsed_s: float = 0.0


@dataclass
class AgentResult:
    answer: str
    steps: int
    messages: list[dict]
    trace: list[TraceEvent]


class ReActAgent:
    def __init__(self, llm: DeepSeekClient, tools: ToolRuntime,
                 max_steps: int = 8, verbose: bool = False,
                 on_event: Callable[[TraceEvent], None] | None = None):
        self.llm = llm
        self.tools = tools
        self.max_steps = max_steps
        self.verbose = verbose
        self.on_event = on_event
        self.trace: list[TraceEvent] = []

    # ── 日志 ────────────────────────────────────────────────────────────
    def _log(self, step: int, kind: str, summary: str,
             detail: dict | None = None, elapsed: float = 0.0) -> None:
        event = TraceEvent(step, kind, summary, detail or {}, elapsed)
        self.trace.append(event)
        if self.on_event is not None:
            try:
                self.on_event(event)
            except Exception:
                # 前端回调失败不能影响 agent 主流程
                pass
        if self.verbose:
            print(f"\n[{step}] {kind.upper()} ({elapsed:.2f}s)")
            print(summary)
            if detail:
                print(json.dumps(detail, ensure_ascii=False, indent=2)[:4000])
        else:
            print(f"[{step}] {kind:<11} {summary}")

    # ── 动作分发 ────────────────────────────────────────────────────────
    def _dispatch(self, action: Action) -> dict:
        name = action.name.strip().lower().replace("-", "_")
        if "__parse_error__" in action.payload:
            return {"ok": False, "tool": name,
                    "error": action.payload["__parse_error__"],
                    "raw": action.payload.get("__raw__", "")}
        if name in ("text_similarity", "similarity", "dedup", "text_dedup"):
            return self.tools.run_similarity(action.payload)
        if name == "calculate":
            expression = action.payload.get("expression", "")
            return self.tools.run_calculator(expression)
        return {"ok": False, "tool": name,
                "error": f"未知工具 {action.name!r}。可用：text_similarity、calculate。"}

    # ── 主循环 ──────────────────────────────────────────────────────────
    def run(self, task: str) -> AgentResult:
        messages: list[dict] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": task},
        ]
        idle_turns = 0

        for step in range(1, self.max_steps + 1):
            started = time.time()
            response = self.llm.chat(messages, tools=[self.tools.calculator.CALCULATOR_TOOL])
            elapsed = time.time() - started
            message = response.choices[0].message
            content = (message.content or "").strip()
            tool_calls = list(message.tool_calls or [])

            if tool_calls:
                # ── Function Calling 分支（工具 2，或模型把工具 1 也写成了 call）──
                assistant_message = {
                    "role": "assistant",
                    "content": message.content or "",
                    "tool_calls": [
                        {
                            "id": call.id,
                            "type": "function",
                            "function": {
                                "name": call.function.name,
                                "arguments": call.function.arguments or "{}",
                            },
                        }
                        for call in tool_calls
                    ],
                }
                messages.append(assistant_message)
                if content:
                    self._log(step, "model", content, {"content": content}, elapsed)
                for call in tool_calls:
                    name = call.function.name
                    try:
                        arguments = json.loads(call.function.arguments or "{}")
                    except json.JSONDecodeError:
                        arguments = {}
                    started_tool = time.time()
                    if name == "calculate":
                        result = self.tools.run_calculator(arguments.get("expression", ""))
                    elif name.strip().lower().replace("-", "_") in (
                            "text_similarity", "similarity", "dedup", "text_dedup"):
                        result = self.tools.run_similarity(arguments)
                    else:
                        result = {"ok": False, "tool": name,
                                  "error": f"未知工具 {name!r}。可用：text_similarity、calculate。"}
                    tool_elapsed = time.time() - started_tool
                    observation = json.dumps(result, ensure_ascii=False)
                    messages.append({
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": observation,
                    })
                    if name == "calculate":
                        summary = (f"calculate({arguments.get('expression', '')!r}) -> "
                                   f"{result.get('result_text', result.get('error', '?'))}")
                    else:
                        summary = f"{name} -> {result.get('verdict', result.get('error', '?'))}"
                    self._log(step, "tool_call", summary, {
                        "tool": name,
                        "arguments": arguments,
                        "result": result,
                        "protocol": "function_calling",
                        "call_id": call.id,
                    }, tool_elapsed)
                idle_turns = 0
                continue

            # ── 文本协议分支：Action / Final Answer ─────────────────────
            parsed = parse_model_output(content)
            if isinstance(parsed, FinalAnswer):
                self._log(step, "final", parsed.text, {"answer": parsed.text}, elapsed)
                return AgentResult(parsed.text, step, messages, self.trace)

            if isinstance(parsed, Action):
                messages.append({"role": "assistant", "content": content})
                self._log(step, "action", f"{parsed.name} {json.dumps(parsed.payload, ensure_ascii=False)[:300]}",
                          {"tool": parsed.name, "arguments": parsed.payload,
                           "protocol": "cli", "raw": content}, elapsed)
                started_tool = time.time()
                result = self._dispatch(parsed)
                tool_elapsed = time.time() - started_tool
                observation = json.dumps(result, ensure_ascii=False)
                messages.append({
                    "role": "user",
                    "content": f"Observation: {observation}",
                })
                if result.get("ok"):
                    summary = (f"{result.get('method_label', result.get('tool'))}: "
                               f"score={result.get('score')} "
                               f"threshold={result.get('threshold')} "
                               f"similar={result.get('similar')}")
                    if result.get("result_text") is not None:
                        summary = f"calculate({result.get('expression')!r}) = {result['result_text']}"
                else:
                    summary = f"工具失败：{result.get('error')}"
                self._log(step, "observation", summary, {
                    "tool": result.get("tool", parsed.name),
                    "result": result,
                    "elapsed_s": round(tool_elapsed, 3),
                }, tool_elapsed)
                idle_turns = 0
                continue

            # ── 既没有 Action 也没有 Final Answer ───────────────────────
            if content and idle_turns >= 1:
                self._log(step, "final", content, {"answer": content}, elapsed)
                return AgentResult(content, step, messages, self.trace)

            self._log(step, "model", content or "(空响应)",
                      {"content": content}, elapsed)
            messages.append({"role": "assistant", "content": content})
            messages.append({
                "role": "user",
                "content": (
                    "请继续。如果要调用工具，请严格输出 Action 和 Action Input；"
                    "如果任务已完成，请输出 Final Answer: <答案>。"
                ),
            })
            idle_turns += 1

        # 超过最大步数：把最后一条模型消息当作答案
        fallback = "（已达到最大步数，未能得到 Final Answer）"
        for message in reversed(messages):
            if message.get("role") == "assistant" and message.get("content"):
                fallback = message["content"]
                break
        self._log(self.max_steps, "error", fallback,
                  {"answer": fallback, "reason": "max_steps"}, 0.0)
        return AgentResult(fallback, self.max_steps, messages, self.trace)


# ============================================================================
# 7. CLI
# ============================================================================

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="简易 ReAct Agent：DeepSeek + CLI 文本去重工具 + Function Calling 计算器",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("task", nargs="*", help="任务描述；不传则运行内置 demo")
    parser.add_argument("--task", dest="task_option", default="", help="任务描述（与位置参数二选一）")
    parser.add_argument("--max-steps", default=8, type=int, help="ReAct 最大轮数")
    parser.add_argument("--model", default=None,
                        help="模型名（默认 DEEPSEEK_MODEL_FLASH 或 deepseek-flash）")
    parser.add_argument("--temperature", default=0.0, type=float)
    parser.add_argument("--max-tokens", default=1500, type=int)
    parser.add_argument("--thinking", action="store_true",
                        help="开启 DeepSeek thinking（默认关闭，更快更稳定）")
    parser.add_argument("--api-key", default=None, help="DeepSeek API key（默认读环境变量）")
    parser.add_argument("--base-url", default=None,
                        help="DeepSeek base URL（默认读 DEEPSEEK_BASE_URL）")
    parser.add_argument("--timeout", default=120, type=int, help="单次 LLM 请求超时秒数")
    parser.add_argument("--similarity-timeout", default=300, type=int,
                        help="CLI 文本工具超时秒数")
    parser.add_argument("--verbose", action="store_true", help="打印完整 ReAct 轨迹")
    parser.add_argument("--save-trace", default="", help="把 trace 另存为 JSON 文件")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    force_utf8()

    task = args.task_option.strip() or " ".join(args.task).strip() or DEFAULT_TASK
    api_key = args.api_key or env_or_registry("DEEPSEEK_API_KEY")
    base_url = (args.base_url or env_or_registry("DEEPSEEK_BASE_URL")
                or DEFAULT_BASE_URL)
    model = args.model or env_or_registry("DEEPSEEK_MODEL_FLASH") or DEFAULT_MODEL

    if not SIMILARITY_CLI.exists():
        print(f"[错误] 找不到文本工具：{SIMILARITY_CLI}", file=sys.stderr)
        return 2

    print("=" * 78)
    print("ReAct Agent · DeepSeek + text_similarity(CLI) + calculate(Function Calling)")
    print("=" * 78)
    print(f"模型       : {model}")
    print(f"Base URL   : {base_url}")
    print(f"API key    : {'已配置（' + str(len(api_key)) + ' 字符）' if api_key else '未配置'}")
    print(f"文本工具   : {SIMILARITY_CLI}")
    print(f"计算器     : {CALCULATOR_FILE}")
    print(f"最大轮数   : {args.max_steps}")
    print(f"任务       : {task}")
    print("-" * 78)

    try:
        calculator = load_calculator_module()
        llm = DeepSeekClient(
            api_key=api_key, base_url=base_url, model=model,
            temperature=args.temperature, max_tokens=args.max_tokens,
            enable_thinking=args.thinking, timeout=args.timeout,
        )
        tools = ToolRuntime(calculator=calculator,
                            similarity_timeout=args.similarity_timeout,
                            verbose=args.verbose,
                            api_key=api_key, base_url=base_url,
                            llm_model=model)
        agent = ReActAgent(llm=llm, tools=tools, max_steps=args.max_steps,
                           verbose=args.verbose)
        result = agent.run(task)
    except AgentError as exc:
        print(f"\n[错误] {exc}", file=sys.stderr)
        return 1

    print("\n" + "=" * 78)
    print("Final Answer")
    print("=" * 78)
    print(result.answer)
    print("=" * 78)
    print(f"共 {result.steps} 轮，{len(result.trace)} 条轨迹")

    if args.save_trace:
        payload = {
            "task": task,
            "model": model,
            "base_url": base_url,
            "steps": result.steps,
            "answer": result.answer,
            "trace": [
                {"step": event.step, "kind": event.kind, "summary": event.summary,
                 "detail": event.detail, "elapsed_s": round(event.elapsed_s, 3)}
                for event in result.trace
            ],
            "messages": result.messages,
        }
        trace_path = Path(args.save_trace).resolve()
        try:
            trace_path.parent.mkdir(parents=True, exist_ok=True)
            trace_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                                  encoding="utf-8")
            print(f"轨迹已保存：{trace_path}")
        except OSError as exc:
            print(f"[警告] trace 保存失败（{type(exc).__name__}: {exc}），"
                  f"但本次任务结果不受影响。", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())
