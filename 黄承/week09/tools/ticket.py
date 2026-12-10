"""
建单工具：把「知识库解决不了」的问题落成一张工单（带副作用的写操作）。

为什么工具集里要有「写」操作：
  前面几个工具都是只读（检索、分类、去重）。只有引入一次「写」，
  才能演示 Agent 真正改变了外部状态——而写操作恰好是最需要参数校验的地方：
  参数错一次就产生一条脏数据，所以宁可拒绝、也不要写出半成品。
"""

import json
import time
from datetime import datetime
from pathlib import Path

from . import messages

OUT_DIR = Path(__file__).resolve().parents[1] / "outputs"
TICKETS_PATH = OUT_DIR / "tickets.jsonl"

PRIORITIES = ("低", "中", "高")
_PRIORITY_ALIAS = {
    "low": "低", "低": "低", "低优先级": "低",
    "medium": "中", "normal": "中", "中": "中", "普通": "中",
    "high": "高", "urgent": "高", "高": "高", "紧急": "高",
}


def _next_ticket_id(day: str) -> str:
    """工单号按天递增：T-YYYYMMDD-NNNN。读现有文件推断序号，确保可复现。"""
    seq = 0
    if TICKETS_PATH.exists():
        for line in TICKETS_PATH.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if str(rec.get("id", "")).startswith(f"T-{day}-"):
                seq += 1
    return f"T-{day}-{seq + 1:04d}"


def create_ticket(summary: str, priority: str = "中", contact: str = "", category: str = "其它") -> dict:
    """
    创建一张客服工单。

    参数校验从严：summary 必填；priority 只接受 低/中/高（兼容 low/medium/high）；
    校验不过直接返回参数错误，不写文件。
    """
    t0 = time.perf_counter()
    result = {"ok": False, "content": "", "error_type": None, "latency_ms": 0, "data": None}

    summary = (summary or "").strip() if isinstance(summary, str) else ""
    if not summary:
        result["error_type"] = "exec_error"
        result["content"] = messages.param_block(
            "create_ticket", "summary", "一句话说明问题（非空字符串）", summary,
            example='summary="物流停滞 5 天未更新，要求催件"',
        )
        return result

    pri = _PRIORITY_ALIAS.get(str(priority or "中").strip().lower())
    if pri is None:
        result["error_type"] = "exec_error"
        result["content"] = messages.param_block(
            "create_ticket", "priority", "低 / 中 / 高 之一", priority, example='priority="高"',
        )
        return result

    day = datetime.now().strftime("%Y%m%d")
    ticket = {
        "id": _next_ticket_id(day),
        "created_at": messages.now_str(),
        "category": str(category or "其它").strip() or "其它",
        "priority": pri,
        "contact": str(contact or "").strip(),
        "summary": summary,
        "status": "待处理",
    }

    try:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        with TICKETS_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(ticket, ensure_ascii=False) + "\n")
    except OSError as e:
        result["error_type"] = "exec_error"
        result["latency_ms"] = int((time.perf_counter() - t0) * 1000)
        result["content"] = messages.fail_block(
            "建单", f"工单写入失败（{type(e).__name__}: {e}）。",
            next_steps=["检查 outputs 目录是否可写", "这是「系统问题」，请如实告知用户建单未成功，不要谎报工单号"],
        )
        return result

    result.update(
        ok=True,
        latency_ms=int((time.perf_counter() - t0) * 1000),
        data=ticket,
        content=messages.ok_block(
            "建单成功",
            f"已创建工单 {ticket['id']}（优先级 {pri}）",
            items=[f"分类：{ticket['category']}", f"联系方式：{ticket['contact'] or '未提供'}"],
            lines=[f"摘要：{summary}"],
            source="客服工单系统",
            as_of=ticket["created_at"],
            note="请把这个工单号原样告知用户，便于后续查询进度。",
        ),
    )
    return result
