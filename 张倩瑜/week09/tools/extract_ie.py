"""
工具 extract_code_entities。

第 7 周的 L2 BERT 抽的是血缘事件（DataDepends 等），不是 Java/Kotlin 语法节点。
因此：
  - 传 text：把这一句直接送进模型，这是它的训练分布；
  - 传 class_name：只解析这一个 class，把每个方法渲染成训练同款的一句英文，再送进模型。
结构清单来自 Kotlin 解析，和模型标注分两节写，不能混称。
"""

from __future__ import annotations

import sys
from functools import lru_cache

from common.paths import IE_CKPT, WEEK07
from tools import messages
from tools.kotlin_index import class_names, resolve_class

TOOL = "extract_code_entities"
_EXAMPLE = '{"class_name":"MarketData"}'
_TEXT_EXAMPLE = (
    '{"text":"In the attached lineage appendix, value_at_risk is dependent on '
    'delta_exposure in market_risk scope; see procedure measure."}'
)


def _device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@lru_cache(maxsize=1)
def _model():
    import torch
    from transformers import AutoModel, AutoTokenizer

    if not IE_CKPT.is_file():
        raise FileNotFoundError(f"缺少第 7 周 checkpoint：{IE_CKPT}")
    sys.path.insert(0, str(WEEK07 / "common"))
    from bio import bio_to_event
    from model_paths import bert_path

    ckpt = torch.load(IE_CKPT, map_location="cpu", weights_only=False)
    labels = ckpt["labels"]

    class BertLinear(torch.nn.Module):
        def __init__(self, model_dir, num_tags):
            super().__init__()
            self.bert = AutoModel.from_pretrained(model_dir)
            self.dropout = torch.nn.Dropout(0.1)
            self.fc = torch.nn.Linear(self.bert.config.hidden_size, num_tags)

        def forward(self, input_ids, attention_mask):
            out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
            return self.fc(self.dropout(out.last_hidden_state))

    model = BertLinear(str(bert_path()), len(labels))
    model.load_state_dict(ckpt["model"])
    model.eval()
    device = _device()
    model.to(device)
    tokenizer = AutoTokenizer.from_pretrained(str(bert_path()))
    return model, tokenizer, labels, bio_to_event, device


def _decode(text: str) -> dict | None:
    import torch

    model, tokenizer, labels, bio_to_event, device = _model()
    enc = tokenizer(
        text, truncation=True, max_length=256,
        return_offsets_mapping=True, return_tensors="pt",
    )
    offsets = enc.pop("offset_mapping")[0].tolist()
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        logits = model(enc["input_ids"], enc["attention_mask"])
    pred = logits.argmax(-1)[0].tolist()
    id2l = {i: lab for i, lab in enumerate(labels)}
    char_tags = ["O"] * len(text)
    mask = enc["attention_mask"][0].tolist()
    for lab_id, (a, b), on in zip(pred, offsets, mask):
        if not on or a == b or a >= len(text):
            continue
        tag = id2l[lab_id]
        if tag.startswith("B-") or tag.startswith("I-"):
            char_tags[a] = tag
            for k in range(a + 1, min(b, len(text))):
                char_tags[k] = ("I-" + tag[2:]) if tag.startswith("B-") else tag
    return bio_to_event(text, char_tags)


def _tok(name: str) -> str:
    return name.replace(".", "_").replace(" ", "_")


def _sentence(method_name: str, output: str, input_name: str) -> str:
    return (
        "In the attached lineage appendix, "
        f"{_tok(output)} is dependent on {_tok(input_name)} "
        f"in market_risk scope; see procedure {_tok(method_name)}."
    )


_TRIGGER_PHRASES = {
    "DataDepends": ["is dependent on", "depends on", "relies on", "is driven by"],
    "DataProduces": ["produces", "outputs", "computes", "generates"],
    "ReportMaps": ["is populated from", "is sourced from", "traces back to", "maps from"],
    "SystemFlow": ["is transferred from", "is ingested from", "is loaded from", "flows from"],
    "TransformDerives": ["is obtained through", "is transformed by", "is calculated using", "is derived via"],
}


def _align_trigger(event: dict | None, text: str) -> dict | None:
    """模型有时只标中触发词的第一个词。句中若有完整短语，把 span 对齐过去。类型和论元不动。"""
    if not event:
        return None
    phrase = next((p for p in _TRIGGER_PHRASES.get(event.get("type"), []) if p in text), None)
    if not phrase:
        return event
    start = text.index(phrase)
    fixed = dict(event)
    fixed["trigger"] = {"text": phrase, "start": start, "end": start + len(phrase)}
    fixed["trigger_aligned"] = True
    return fixed


def _format_event(event: dict | None) -> list[str]:
    if not event:
        return [
            "模型暂无事件：BERT 把这句标成了 O，没有触发词。",
            "这是模型输出，不是接口故障。不要把结构清单改写成 DataDepends 或其他事件。",
        ]
    lines = [f"事件类型：{event.get('type')}"]
    trig = (event.get("trigger") or {}).get("text", "")
    if event.get("trigger_aligned"):
        lines.append(f"触发词：{trig}（span 已对齐到句中的完整短语；类型和论元仍是 BERT 标注）")
    else:
        lines.append(f"触发词：{trig}")
    for arg in event.get("args") or []:
        lines.append(f"论元 {arg.get('role')}：{arg.get('text')}")
    if not event.get("args"):
        lines.append("论元：无。缺的角色不要补。")
    return lines


def _structural(cls, method_name: str) -> list[str]:
    lines = [
        f"class：{cls.name}（{cls.kind}）",
        f"文件：{cls.file}",
        "字段：" + (", ".join(cls.fields) if cls.fields else "无"),
    ]
    methods = cls.methods
    if method_name:
        methods = [m for m in methods if m.name.lower() == method_name.lower()]
        if not methods:
            known = "、".join(m.name for m in cls.methods) or "无"
            lines.append(f"方法 {method_name} 不在这个 class 里。已有方法：{known}")
            return lines
    shown, note = messages.truncate(methods, 6)
    for m in shown:
        locals_ = ", ".join(n for n, _ in m.locals[:10]) or "无"
        ret = ", ".join(m.returns) or "无显式返回名"
        params = ", ".join(m.params) or "无"
        lines.append(
            f"method {m.name} · 参数 {params} · 局部变量 {locals_} · 返回用到 {ret}"
        )
    if note:
        lines.append(note)
    lines.append("以上结构清单来自 Kotlin 解析，不是第 7 周模型。")
    return lines


def run(args: dict) -> dict:
    class_name = str(args.get("class_name") or "").strip()
    method_name = str(args.get("method_name") or "").strip()
    text = str(args.get("text") or "").strip()
    if not class_name and not text:
        return {
            "ok": False,
            "error_type": "exec_error",
            "content": messages.param_block(
                TOOL, "class_name 或 text",
                "二选一：一个 class 简单名，或一句血缘英文",
                "",
                _EXAMPLE + " 或 " + _TEXT_EXAMPLE,
            ),
        }
    if class_name and any(ch in class_name for ch in " \n\t/\\"):
        return {
            "ok": False,
            "error_type": "exec_error",
            "content": messages.param_block(
                TOOL, "class_name", "单个 class 简单名", class_name, _EXAMPLE,
            ),
        }

    sections: list[str] = []
    scope = "单句文本"
    try:
        if text:
            if len(text) > 800:
                text = text[:800]
                sections.append("text 超过 800 字符，已截断后再抽取。被截掉的部分没有参与模型。")
            event = _align_trigger(_decode(text), text)
            sections.append("输入文本：" + text)
            sections.extend(_format_event(event))
        if class_name:
            cls, suggestions = resolve_class(class_name)
            if cls is None:
                hint = "、".join(suggestions) if suggestions else "、".join(class_names()[:8])
                return {
                    "ok": False,
                    "error_type": "empty",
                    "content": messages.empty_block(
                        "实体抽取",
                        f"class {class_name}",
                        ["main 源码中没有这个类型", "信用风险术语不会自动对应到这个市场风险仓库"],
                        [f"改用已有 class：{hint}", "或改传 text，直接抽一句血缘英文"],
                    ),
                }
            scope = f"class {cls.name}"
            sections.extend(_structural(cls, method_name))
            picked = cls.methods
            if method_name:
                picked = [m for m in picked if m.name.lower() == method_name.lower()]
            picked = [m for m in picked if m.inputs or m.returns or m.params][:4]
            if not picked:
                sections.append(
                    "这个 class 没有可渲染的方法体。模型没有句子可抽。"
                    "不要把字段列表说成模型抽出的事件。"
                )
            else:
                sections.append(
                    f"下面 {len(picked)} 句由源码渲染（触发词 is dependent on 来自模板）。"
                    "点号改成了下划线。只相信模型标出的论元。"
                )
                for m in picked:
                    output = m.returns[0] if m.returns else m.name
                    incoming = m.inputs[0] if m.inputs else (m.params[0] if m.params else "source")
                    sent = _sentence(m.name, output, incoming)
                    event = _align_trigger(_decode(sent), sent)
                    sections.append("渲染句：" + sent)
                    sections.extend(_format_event(event))
    except FileNotFoundError as e:
        return {
            "ok": False,
            "error_type": "exec_error",
            "content": messages.fail_block(
                "实体抽取",
                "第 7 周抽取模型没有加载成功。",
                str(e),
                ["确认 week07/outputs/l2_bert.pt 还在", "或只问数据流，改调 joern_dataflow"],
            ),
        }
    except Exception as e:
        return {
            "ok": False,
            "error_type": "exec_error",
            "content": messages.fail_block(
                "实体抽取",
                "抽取模型在推理时失败。",
                f"{type(e).__name__}: {e}",
                ["缩短 text 或指定一个更小的 class 再试", "不要用规则猜事件类型"],
            ),
        }

    return {
        "ok": True,
        "error_type": None,
        "content": messages.ok_block(
            "实体抽取",
            "第 7 周 L2 BERT 的事件标注，外加 Kotlin 结构清单。",
            sections,
            source="week07 outputs/l2_bert.pt · 模型卡 role_macro_f1 0.9821（验证集历史分数，不是本句置信度）",
            scope=scope,
            as_of=messages.now_str(),
            note="事件类型只有 DataDepends、DataProduces、ReportMaps、SystemFlow、TransformDerives。没标出的角色就是没有。",
        ),
    }
