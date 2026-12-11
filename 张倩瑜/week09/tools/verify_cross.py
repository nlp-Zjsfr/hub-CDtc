"""
工具 verify_dependency。

第 8 周 CrossEncoder：两段文本拼在一起，输出二分类。
正类在训练里既包含「同一业务对象」也包含「存在依赖」，本工具不把两者拆开。
分数是这一对的 P(正类)，不是源码事实。
"""

from __future__ import annotations

from functools import lru_cache

from common.paths import CROSS_CKPT
from tools import messages
from tools.week08_loader import bert_dir, model_classes

TOOL = "verify_dependency"
_EXAMPLE = (
    '{"left":"delta-normal VaR uses z * volatility * abs(delta * spot)",'
    '"right":"ParametricVarCalculator.measure assigns valueAtRisk from exposure and volatility"}'
)


@lru_cache(maxsize=1)
def _model():
    import torch
    from transformers import BertTokenizer

    if not CROSS_CKPT.is_file():
        raise FileNotFoundError(f"缺少第 8 周 cross-encoder checkpoint：{CROSS_CKPT}")
    _Bi, CrossEncoder = model_classes()
    ckpt = torch.load(CROSS_CKPT, map_location="cpu", weights_only=False)
    args = ckpt.get("args") or {}
    bert = str(bert_dir())
    model = CrossEncoder(bert, num_hidden_layers=args.get("num_hidden_layers") or 4)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    tokenizer = BertTokenizer.from_pretrained(bert)
    card = float(ckpt.get("val_f1_pos") or 0.9785)
    return model, tokenizer, device, card


def run(args: dict) -> dict:
    left = str(args.get("left") or "").strip()
    right = str(args.get("right") or "").strip()
    if not left or not right:
        return {
            "ok": False,
            "error_type": "exec_error",
            "content": messages.param_block(
                TOOL, "left 和 right",
                "两侧都要有文本，各 1 到 500 字符",
                {"left": left, "right": right},
                _EXAMPLE,
            ),
        }
    notes = []
    if len(left) > 500:
        left = left[:500]
        notes.append("left 超过 500 字符，已截断。")
    if len(right) > 500:
        right = right[:500]
        notes.append("right 超过 500 字符，已截断。")
    if left == right:
        notes.append("两侧文本完全相同。相同文本容易被判成正类，这不能当成新的依赖证据。")

    try:
        import torch

        model, tokenizer, device, card = _model()
        enc = tokenizer(
            left, right, truncation=True, max_length=256, return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            logits = model(enc["input_ids"], enc["attention_mask"], enc["token_type_ids"])
        prob = torch.softmax(logits, dim=-1)[0]
        p_neg = float(prob[0])
        p_pos = float(prob[1])
    except FileNotFoundError as e:
        return {
            "ok": False,
            "error_type": "exec_error",
            "content": messages.fail_block(
                "依赖判定", "CrossEncoder 没有加载成功。", str(e),
                ["确认 week08/outputs/checkpoints/crossencoder_best.pt 还在"],
            ),
        }
    except Exception as e:
        return {
            "ok": False,
            "error_type": "exec_error",
            "content": messages.fail_block(
                "依赖判定", "CrossEncoder 推理失败。", f"{type(e).__name__}: {e}",
                ["缩短 left / right 后重试", "不要自己写一个概率"],
            ),
        }

    label = "正类" if p_pos >= 0.5 else "负类"
    lines = notes + [
        f"判定：{label}",
        f"P(正类) {messages.num(p_pos)}",
        f"P(负类) {messages.num(p_neg)}",
        "切分规则：P(正类) >= 0.5000 为正类，否则为负类。",
        f"模型卡验证集正例 F1 {messages.num(card)}。这是历史分数，不是这一对的置信度。这一对只看上面的 P(正类)。",
        "正类在第 8 周训练里混合了去重（同一业务对象）和依赖（上下游）。本工具不区分这两种。",
        "left：" + left,
        "right：" + right,
    ]
    return {
        "ok": True,
        "error_type": None,
        "content": messages.ok_block(
            "依赖判定",
            f"CrossEncoder 将这一对判为{label}。",
            lines,
            source="week08 crossencoder_best.pt · bert-base-uncased 前 4 层",
            scope="一对文本",
            as_of=messages.now_str(),
            note="负类表示按该模型这两段不是同一对象、也看不出依赖。不要改口成源码里存在调用。源码调用以 joern_dataflow 的变量流向为准。",
        ),
    }
