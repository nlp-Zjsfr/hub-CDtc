"""
本地事件抽取工具：把 week7 训练好的 RoBERTa 事件抽取模型接成 Agent 工具。

对 Agent 来说，这只是一个普通函数：文本进，结构化事件出。模型是 RoBERTa
（149 个 BIO 标签、13 类事件），但 Function Call 这一层完全看不见「模型」，
它只看得见 registry 里那条 schema 的 description。

三条设计约束，都是实测出来的：

1. 模块顶层不 import torch。registry 一 import 本文件，CLI 模式、no-tools 基线和
   评测脚本都会跟着加载 torch（3–5 秒）并且强依赖它；重导入全部放进 _get_service()，
   第一次真正调用工具时才付出这个代价。
2. 不 strip 原文再传。模型返回的 span 是相对传入文本的字符 offset，
   先去掉首尾空白会让后面所有位置整体偏移。
3. 上限 2000 字。不是模型跑不动（1320 字实测 890ms），而是调用方是 LLM：
   它得把原文逐字复制进工具参数，再长就会概括或抄错，抄错一个字符 span 全错。
"""

import sys
import threading
import time
from pathlib import Path

from . import messages

CODE_ROOT = Path(__file__).resolve().parents[1]
VENDOR = CODE_ROOT / "third_party" / "event_extract"
CKPT_PATH = CODE_ROOT / "models" / "roberta_crf_256.pt"
BERT_PATH = CODE_ROOT / "models" / "chinese-roberta-wwm-ext"

MODEL_NAME = "roberta_crf_256"
MIN_CHARS = 10
MAX_CHARS = 2000
MAX_EVENTS = 10
MAX_ARGS_PER_EVENT = 10

_service = None
_load_lock = threading.Lock()
_infer_lock = threading.Lock()


def _fail(error_type: str, content: str, latency_ms: int = 0, data=None) -> dict:
    return {"ok": False, "error_type": error_type, "content": content,
            "latency_ms": latency_ms, "data": data}


def _get_service():
    """懒加载单例。第一次调用约 10 秒（加载 390MB 权重 + CUDA 预热）。"""
    global _service
    if _service is not None:
        return _service

    with _load_lock:
        if _service is not None:
            return _service

        required = [
            CKPT_PATH,
            BERT_PATH / "config.json",
            BERT_PATH / "pytorch_model.bin",
            VENDOR / "data" / "processed" / "event_schema.json",
            VENDOR / "service" / "extract_service.py",
        ]
        missing = [str(p) for p in required if not p.exists()]
        if missing:
            raise FileNotFoundError("缺少模型或代码文件：" + "；".join(missing))

        try:
            import torch
        except Exception as e:  # noqa: BLE001
            raise RuntimeError(f"当前解释器没有可用的 torch：{type(e).__name__}: {e}") from e

        # extract_service 会自己把 ../common 加进 sys.path，这里只需要加 service 目录
        service_dir = str(VENDOR / "service")
        if service_dir not in sys.path:
            sys.path.insert(0, service_dir)

        from extract_service import ExtractService

        svc = ExtractService(
            backend="joint",
            joint_ckpt=str(CKPT_PATH),
            bert_path=str(BERT_PATH),
            device="cuda" if torch.cuda.is_available() else "cpu",
        )
        svc.load()
        _service = svc
        return _service


def _review_note(reasons: list[str]) -> str:
    """把服务层的复核原因翻成人能读的一句话。"""
    if not reasons:
        return ""
    bits = []
    for r in reasons[:3]:
        if r.startswith("low_confidence("):
            bits.append("置信度低" + r[len("low_confidence"):])
        elif r.startswith("missing_core_role:"):
            bits.append("缺少核心角色：" + r.split(":", 1)[1])
        elif r.startswith("enum_mismatch:"):
            bits.append("枚举取值不合法：" + r.split(":", 1)[1])
        elif r == "no_event":
            bits.append("没有识别到事件")
        else:
            bits.append(r)
    return "⚠ 需复核：" + "；".join(bits)


def _format_event(idx: int, ev: dict, reasons: list[str]) -> list[str]:
    trig = ev.get("trigger") or {}
    conf = float(ev.get("confidence") or 0.0)
    out = [
        f"{idx}. {ev.get('type', '未知')} · 触发词「{trig.get('text') or '无'}」"
        f" · 第 {int(ev.get('sent_idx') or 0) + 1} 句 · 置信度 {conf:.2f}"
    ]
    args = ev.get("args") or []
    for a in args[:MAX_ARGS_PER_EVENT]:
        suffix = "（正则兜底）" if a.get("source") == "regex" else ""
        out.append(f"   - {a.get('role', '')}：{a.get('text', '')}{suffix}")
    if len(args) > MAX_ARGS_PER_EVENT:
        out.append(f"   - ……另有 {len(args) - MAX_ARGS_PER_EVENT} 个论元未显示")
    note = _review_note(reasons)
    if note:
        out.append("   " + note)
    return out


def extract_events(text: str) -> dict:
    """
    从一段中文公告原文里抽事件。

    返回 {ok, content, error_type, latency_ms, data}，和另外 6 个工具同一套结构。
    长度按字符数算，不是 token 数。
    """
    started = time.perf_counter()

    if not isinstance(text, str):
        return _fail("exec_error", messages.param_block(
            "extract_events", "text", "10–2000 字的公告原文", type(text).__name__))

    n_chars = len(text)
    if n_chars < MIN_CHARS:
        return _fail("exec_error", messages.param_block(
            "extract_events", "text", f"{MIN_CHARS}–{MAX_CHARS} 字的公告原文",
            f"{n_chars} 字（太短）",
            example="公司拟回购1200万股，交易金额约1.2亿元，占总股本的3.5%。"))

    truncated = n_chars > MAX_CHARS
    body = text[:MAX_CHARS] if truncated else text

    try:
        svc = _get_service()
    except Exception as e:  # noqa: BLE001
        return _fail("exec_error", messages.fail_block(
            "事件抽取",
            f"本地模型加载失败：{type(e).__name__}: {e}",
            next_steps=[
                "确认用 D:\\anaconda\\envs\\py314\\python.exe 启动（该环境有 torch/transformers）",
                "确认 code/models/roberta_crf_256.pt 与 code/models/chinese-roberta-wwm-ext/ 存在",
                "先在项目根目录手工跑一次 python -c \"import torch, transformers\" 排查依赖",
            ],
        ), int((time.perf_counter() - started) * 1000))

    try:
        with _infer_lock:
            out = svc.extract_document({"id": "tool", "title": "", "text": body})
    except Exception as e:  # noqa: BLE001
        return _fail("exec_error", messages.fail_block(
            "事件抽取", f"模型推理失败：{type(e).__name__}: {e}",
            next_steps=[
                "把原文缩短到 500 字以内重试一次",
                "仍然失败就说明是模型/环境问题，改用原文直接回答，不要编造事件",
            ],
        ), int((time.perf_counter() - started) * 1000))

    all_events = out.get("events") or []
    kept = all_events[:MAX_EVENTS]
    dropped = len(all_events) - len(kept)

    sent_reasons = {}
    for rec in out.get("sentences") or []:
        sent_reasons[rec.get("sent_idx")] = rec.get("review_reasons") or []

    data = {
        "model": MODEL_NAME,
        "device": str(svc.device),
        "n_sentences": int(out.get("n_sentences") or 0),
        "n_events": len(kept),
        "dropped_events": dropped,
        "truncated": truncated,
        "input_chars": n_chars,
        "analyzed_chars": len(body),
        "needs_review": bool(out.get("needs_review")),
        "events": [
            {
                "type": ev.get("type"),
                "trigger": ev.get("trigger"),
                "args": ev.get("args") or [],
                "confidence": ev.get("confidence"),
                "sent_idx": ev.get("sent_idx"),
                "review_reasons": sent_reasons.get(ev.get("sent_idx"), []),
            }
            for ev in kept
        ],
    }
    latency = int((time.perf_counter() - started) * 1000)

    # 没抽到不是故障：模型正常跑完了，只是这段文本没有事件。
    # 不用 fail 的语气，否则模型会反复重试同一段文本。
    if not kept:
        content = messages.ok_block(
            "事件抽取",
            f"模型正常跑完（共 {data['n_sentences']} 句），但没有识别到事件",
            source=MODEL_NAME,
            note=("可能原因：这段文本不是公告句式，或描述的事件不在这 13 类里。"
                  "这不是调用失败，不要用同一段文本重试；"
                  "可以直接根据原文回答，或请用户补充更完整的公告段落。"),
        )
        if truncated:
            content += f"\n注意：原文 {n_chars} 字，只分析了前 {MAX_CHARS} 字。"
        return {"ok": True, "error_type": "empty", "content": content,
                "latency_ms": latency, "data": data}

    lines = []
    for i, ev in enumerate(kept, 1):
        lines.extend(_format_event(i, ev, sent_reasons.get(ev.get("sent_idx"), [])))

    any_review = any(sent_reasons.get(ev.get("sent_idx")) for ev in kept)
    notes = []
    if truncated:
        notes.append(f"原文 {n_chars} 字，只分析了前 {MAX_CHARS} 字，后面的事件没有覆盖。")
    if dropped:
        notes.append(f"另有 {dropped} 个事件未显示（单次上限 {MAX_EVENTS} 个）。")
    if any_review:
        notes.append("标 ⚠ 的句子建议人工复核；置信度低不等于一定错，但不要当作确定事实。")

    content = messages.ok_block(
        "事件抽取",
        f"抽取到 {len(kept)} 个事件（共 {data['n_sentences']} 句）",
        lines=lines,
        source=MODEL_NAME,
        note="\n".join(notes) if notes else None,
    )
    return {"ok": True, "error_type": None, "content": content,
            "latency_ms": latency, "data": data}
