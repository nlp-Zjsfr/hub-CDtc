"""
事件抽取工具：封装 Week07 训练好的 BERT+CRF 联合事件抽取服务（ExtractService）。

为什么用子进程（subprocess）跨周调用：
  week09/code 与 week07/code 各自都有一个名为 `common/` 的顶层包。
  如果直接在进程内修改 sys.path 导入 week07，Python 会命中已经缓存的
  week09/code/common，导致导入冲突。
  用子进程在 week07/code 目录下独立加载模型，彻底隔离依赖，且不改动 week07 任何文件。
"""

import json
import subprocess
import sys
import time
from pathlib import Path

from . import messages

# 当前文件位于：张佳宁/week09/code/tools/event_extract.py
# parents[3] 对应 张佳宁/
WEEK07_ROOT = Path(__file__).resolve().parents[3] / "week07" / "code"

# 在 week07/code 子进程中执行的轻量调用脚本，通过 stdin/stdout 交换 JSON
_WORKER_CODE = r"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

root = Path(os.getcwd())
sys.path.insert(0, str(root / "common"))
sys.path.insert(0, str(root / "service"))

from transformers import BertTokenizerFast
from extract_service import ExtractService

payload = json.loads(sys.stdin.read())
svc = ExtractService(backend="joint")
svc.load()
# 兼容新版 transformers：ExtractService 默认用了慢速 BertTokenizer，不支持 word_ids()，替换为 Fast 版本
svc.tokenizer = BertTokenizerFast.from_pretrained(svc.bert_path)
result = svc.extract_document({
    "id": "agent_req",
    "title": payload.get("title", ""),
    "text": payload.get("text", ""),
})

out = {
    "checkpoint": Path(svc.joint_ckpt).name if svc.joint_ckpt else "",
    "n_sentences": result["n_sentences"],
    "needs_review": result["needs_review"],
    "events": result["events"],
}
print("<<<JSON_START>>>")
print(json.dumps(out, ensure_ascii=False))
"""


def extract_financial_events(text: str, title: str = "") -> dict:
    """
    从财经公告或新闻文本中抽取结构化金融事件（如股份回购、股东增减持、企业收购、中标、高管变动等）
    及其角色论元（公司、金额、日期、数量、比例等）。
    """
    started = time.perf_counter()
    clean_text = (text or "").strip()
    clean_title = (title or "").strip()

    # 1. 参数校验：给模型明确的正确示例，避免原样重发
    if len(clean_text) < 6:
        return {
            "ok": False,
            "content": messages.param_block(
                "extract_financial_events",
                "text",
                "长度不少于 6 个字的中文公告或财经新闻文本",
                text,
                example='{"text": "贵州茅台公告称，公司拟以集中竞价方式回购股份，回购金额30亿元至60亿元。"}',
            ),
            "error_type": "exec_error",
            "latency_ms": 0,
            "data": None,
        }

    if not WEEK07_ROOT.exists():
        return {
            "ok": False,
            "content": messages.fail_block(
                "事件抽取",
                f"找不到 Week07 目录：{WEEK07_ROOT}",
                ["检查目录结构是否完整"],
            ),
            "error_type": "exec_error",
            "latency_ms": 0,
            "data": None,
        }

    # 2. 启动子进程调用 Week07 ExtractService
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _WORKER_CODE],
            input=json.dumps({"text": clean_text, "title": clean_title}, ensure_ascii=False),
            cwd=str(WEEK07_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
    except subprocess.TimeoutExpired:
        ms = int((time.perf_counter() - started) * 1000)
        return {
            "ok": False,
            "content": messages.fail_block(
                "事件抽取",
                "Week07 事件抽取模型推理超时（超过 60 秒）",
                ["缩短输入文本长度后重试，或仅摘取关键段落"],
            ),
            "error_type": "timeout",
            "latency_ms": ms,
            "data": None,
        }

    ms = int((time.perf_counter() - started) * 1000)
    stdout = proc.stdout or ""
    if proc.returncode != 0 or "<<<JSON_START>>>" not in stdout:
        err_msg = (proc.stderr or stdout or "未知错误").strip().splitlines()
        brief_err = err_msg[-1] if err_msg else "子进程执行失败"
        return {
            "ok": False,
            "content": messages.fail_block(
                "事件抽取",
                f"模型服务调用失败：{brief_err}",
                ["确认 Week07 的 torch/transformers 环境与 checkpoint 正常"],
            ),
            "error_type": "exec_error",
            "latency_ms": ms,
            "data": None,
        }

    raw_json = stdout.split("<<<JSON_START>>>", 1)[1].strip()
    data = json.loads(raw_json)
    events = data.get("events") or []
    ckpt_name = data.get("checkpoint") or "bert_crf_256.pt"

    # 3. 空结果单独走 empty_block（与接口故障严格区分）
    if not events:
        return {
            "ok": False,
            "content": messages.empty_block(
                "事件抽取",
                "文本中的结构化金融事件",
                reasons=["该文本可能只是常规描述或不含已定义的金融事件类型", "关键触发词不明显"],
                next_steps=["向用户说明未抽取到明确金融事件，可提供更具体的公告原文段落"],
            ),
            "error_type": "empty",
            "latency_ms": ms,
            "data": data,
        }

    # 4. 成功返回：使用 ok_block，附带置信度、复核提示、模型来源与时间
    shown, trunc_note = messages.truncate_list(events, limit=10)
    lines = []
    for idx, ev in enumerate(shown, 1):
        trig = (ev.get("trigger") or {}).get("text", "-")
        conf = messages.num(ev.get("confidence", 0.0), 2)
        args_str = "；".join(
            f"{a['role']}={a['text']}" for a in (ev.get("args") or [])
        ) or "无已识别论元"
        lines.append(f"{idx}. [{ev['type']}] 触发词：{trig}（置信度 {conf}） | 论元：{args_str}")

    note_parts = []
    if trunc_note:
        note_parts.append(trunc_note)
    if data.get("needs_review"):
        note_parts.append("提示：部分句子置信度偏低或缺少核心论元，建议人工复核。")

    content = messages.ok_block(
        tag="事件抽取",
        headline=f"共抽取到 {len(events)} 个金融事件（切分 {data.get('n_sentences', 1)} 段）",
        lines=lines,
        source=f"Week07 BERT+CRF ({ckpt_name})",
        as_of=messages.now_str(),
        note=" ".join(note_parts) if note_parts else None,
    )
    return {
        "ok": True,
        "content": content,
        "error_type": None,
        "latency_ms": ms,
        "data": data,
    }
