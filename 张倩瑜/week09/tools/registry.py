"""四个工具，一处 schema。Function Call 与 CLI 都从这里执行。"""

from __future__ import annotations

import json
import os
import time

from tools import messages
from tools.embed_bi import run as embed_run
from tools.extract_ie import run as extract_run
from tools.joern_flow import run as flow_run
from tools.verify_cross import run as verify_run

_FUNCS = {
    "joern_dataflow": flow_run,
    "extract_code_entities": extract_run,
    "semantic_embed": embed_run,
    "verify_dependency": verify_run,
}


def get_specs() -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": "joern_dataflow",
                "description": (
                    "查看 damianhoward/risk-engine 里某一个 class 的变量数据流。"
                    "必须提供 class_name。不提供就不要调用，禁止用空参数扫描全仓库。"
                    "可选 method_name、variable 缩小范围。"
                    "本机若没有 Joern，返回会标明 local-def-use，那不是 CPG/DDG。"
                    "信用风险的 EAD/PD/LGD 在这个仓库里没有对应 class，不要拿期权定价 class 去冒充。"
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "class_name": {
                            "type": "string",
                            "description": "Kotlin class 简单名，例如 BlackScholesPricer、ParametricVarCalculator、MarketData。",
                        },
                        "method_name": {
                            "type": "string",
                            "description": "可选。方法名，例如 priceValue 或 measure。",
                        },
                        "variable": {
                            "type": "string",
                            "description": "可选。只看这个局部变量及其下游，例如 spot 或 valueAtRisk。",
                        },
                    },
                    "required": ["class_name"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "extract_code_entities",
                "description": (
                    "用第 7 周 BERT 信息抽取模型标注血缘事件："
                    "DataDepends、DataProduces、ReportMaps、SystemFlow、TransformDerives，"
                    "以及 class 的结构清单（method、field、局部变量、返回用到的名字）。"
                    "分析源码时必须给 class_name，一次一个 class。"
                    "分析一句现成的英文血缘描述时改传 text，不要同时扫仓库。"
                    "结构清单和模型事件是两节，回答时不要混称。"
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "class_name": {"type": "string", "description": "可选。一个 class 简单名。与 text 至少给一个。"},
                        "method_name": {"type": "string", "description": "可选。只渲染这个方法。"},
                        "text": {"type": "string", "description": "可选。一句英文血缘描述，直接送入抽取模型。"},
                    },
                    "required": [],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "semantic_embed",
                "description": (
                    "用第 8 周 BiEncoder 对一段英文做语义向量，并在目录中按余弦召回候选。"
                    "目录含风险引擎的 method/field，也含 EAD、PD、LGD 等业务词表。"
                    "词表条目不是源码。超过阈值只是候选，确认依赖要再调 verify_dependency。"
                    "不要要求返回完整 768 维向量。"
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string", "description": "要编码的英文描述。"},
                        "top_k": {"type": "integer", "description": "召回条数，1 到 8，默认 5。"},
                    },
                    "required": ["text"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "verify_dependency",
                "description": (
                    "用第 8 周 CrossEncoder 判断左右两段文本是正类还是负类。"
                    "正类混合了「业务上是同一个对象」和「存在依赖」，工具不拆开这两种意思。"
                    "left 和 right 都必填。概率只引用工具返回的 P(正类)，不要改写。"
                    "源码里有没有赋值，以 joern_dataflow 为准，不要用这个分数反推代码调用。"
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "left": {"type": "string", "description": "左侧文本。"},
                        "right": {"type": "string", "description": "右侧文本。"},
                    },
                    "required": ["left", "right"],
                },
            },
        },
    ]


def _forced(tool: str) -> str | None:
    raw = os.getenv("LINEAGE_FORCE_ERROR", "").strip()
    if not raw:
        return None
    try:
        spec = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if spec.get("tool") not in {tool, "*"}:
        return None
    kind = spec.get("kind")
    if kind in {"exec_error", "empty", "timeout"}:
        return kind
    return None


def dispatch(tool: str, args: dict | None) -> dict:
    started = time.perf_counter()
    args = args or {}
    if not isinstance(args, dict):
        args = {}

    def finish(payload: dict) -> dict:
        payload["latency_ms"] = int((time.perf_counter() - started) * 1000)
        payload.setdefault("ok", False)
        payload.setdefault("error_type", None if payload["ok"] else "exec_error")
        payload.setdefault("content", "")
        return payload

    kind = _forced(tool)
    if kind == "timeout":
        return finish({
            "ok": False,
            "error_type": "timeout",
            "content": messages.timeout_block(
                "注入", f"{tool} 被评测注入为超时", 1,
                ["不要原样重试同一组参数", "告诉用户这一步超时，缺少的边不要编"],
            ),
        })
    if kind == "empty":
        return finish({
            "ok": False,
            "error_type": "empty",
            "content": messages.empty_block(
                "注入", f"{tool} 的这次查询",
                ["评测注入了空结果，库在这次调用下没有返回对象"],
                ["换一个明确的 class 或一对文本", "不要用别的工具的历史分数顶上"],
            ),
        })
    if kind == "exec_error":
        return finish({
            "ok": False,
            "error_type": "exec_error",
            "content": messages.fail_block(
                "注入", f"{tool} 被评测注入为调用失败。",
                "这是注入的失败，不是空数据。",
                ["停止重试这一组参数", "向用户说明调用失败，不要补血缘"],
            ),
        })

    func = _FUNCS.get(tool)
    if func is None:
        return finish({
            "ok": False,
            "error_type": "exec_error",
            "content": messages.fail_block(
                "工具", f"没有名为 {tool} 的工具。",
                "名称不在四个工具之内。",
                ["改用 joern_dataflow、extract_code_entities、semantic_embed、verify_dependency 之一"],
            ),
        })
    try:
        payload = func(args)
    except Exception as e:
        payload = {
            "ok": False,
            "error_type": "exec_error",
            "content": messages.fail_block(
                "工具", f"{tool} 抛出了未处理的异常。",
                f"{type(e).__name__}: {e}",
                ["检查参数后换一组参数再调用", "不要把异常当成一条血缘"],
            ),
        }
    return finish(payload)
