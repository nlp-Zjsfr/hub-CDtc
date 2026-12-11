# -*- coding: utf-8 -*-
"""
语种识别工具 detect_language：把第三周训练的字符级 RNN 语种分类器封装成工具。

模型结构：Embedding → RNN → 掩码 MaxPool → LayerNorm → Dropout → Linear。
预处理必须和训练时一致：NFKC → 小写 → 只保留字母(L)与组合符号(M)。
模型是 8 类闭集分类器（ar/en/es/hi/ja/pt/ru/zh），遇到法语、德语也会强行归类，
所以返回给模型的消息里把这个边界写明。
"""
import os
import time
import unicodedata
from pathlib import Path

from . import messages

MODEL_PATH = Path(os.getenv("LANGID_MODEL") or Path(__file__).resolve().parent.parent / "models" / "langid_rnn_v8.pt")


class LangIdModel:
    """懒加载：第一次预测才 import torch 并读权重，避免拖慢整个 Agent 启动。"""

    def __init__(self, path):
        self.path = Path(path)
        self.model = None

    def _load(self):
        import torch
        from torch import nn
        if not self.path.exists():
            raise FileNotFoundError(f"模型文件不存在：{self.path}")
        ckpt = torch.load(self.path, map_location="cpu", weights_only=True)
        self.torch = torch
        self.labels = list(ckpt["labels"])
        self.vocab = dict(ckpt["vocab"])
        self.maxlen = int(ckpt["maxlen"])
        embed_dim, hidden_dim = int(ckpt["embed_dim"]), int(ckpt["hidden_dim"])
        vocab_size, num_labels = len(self.vocab), len(self.labels)

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
                self.rnn = nn.RNN(embed_dim, hidden_dim, batch_first=True)
                self.norm = nn.LayerNorm(hidden_dim)
                self.dropout = nn.Dropout(0.3)
                self.fc = nn.Linear(hidden_dim, num_labels)

            def forward(self, x):
                mask = (x != 0).unsqueeze(-1)
                h, _ = self.rnn(self.embedding(x))
                h = h.masked_fill(~mask, -1e9)          # 补齐位不参与最大池化
                return self.fc(self.dropout(self.norm(h.max(dim=1)[0])))

        net = Net()
        net.load_state_dict(ckpt["state_dict"])
        net.eval()
        self.model = net

    @staticmethod
    def normalize(text):
        t = unicodedata.normalize("NFKC", text).lower()
        kept = []
        for ch in t:
            if unicodedata.category(ch)[0] in ("L", "M"):
                kept.append(ch)
        return "".join(kept)

    def predict(self, text):
        """返回 (字符数, [(语种, 概率)...] 前三)。"""
        if self.model is None:
            self._load()
        chars = self.normalize(text)
        ids = []
        for ch in chars[: self.maxlen]:
            ids.append(self.vocab.get(ch, 1))
        while len(ids) < self.maxlen:
            ids.append(0)
        with self.torch.no_grad():
            probs = self.torch.softmax(self.model(self.torch.tensor([ids])), dim=1)[0]
        top = probs.topk(min(3, len(self.labels)))
        pairs = []
        for p, i in zip(top.values.tolist(), top.indices.tolist()):
            pairs.append((self.labels[i], p))
        return len(chars), pairs


_MODEL = LangIdModel(MODEL_PATH)


def warmup():
    """服务启动前在主线程加载一次（MCP 工作线程里首次加载 torch 可能卡住）。"""
    try:
        _MODEL._load()
    except Exception:
        pass


def _result(ok, content, error_type=None, started=0.0, data=None):
    return {"ok": ok, "content": content, "error_type": error_type,
            "latency_ms": int((time.perf_counter() - started) * 1000), "data": data}


def detect_language(text):
    """判断文本语种，返回统一结构 {ok, content, error_type, latency_ms, data}。"""
    started = time.perf_counter()
    text = str(text or "").strip()
    example = 'detect_language(text="El Banco Central elevó las tasas de interés.")'
    if len(text) < 3:
        return _result(False, messages.param_block("detect_language", "text", "至少 3 个字符的原文", text, example),
                       "exec_error", started)
    if not LangIdModel.normalize(text):
        return _result(False, messages.param_block("detect_language", "text", "含字母的文本（不能只有数字/标点）", text, example),
                       "exec_error", started)
    try:
        n_chars, top = _MODEL.predict(text)
    except FileNotFoundError as e:
        return _result(False, messages.fail_block("语种", str(e), ["把 langid_rnn_v8.pt 放进 models/ 或设置 LANGID_MODEL", "语种工具不可用不影响其他工具"]),
                       "exec_error", started)
    except Exception as e:
        return _result(False, messages.fail_block("语种", f"模型加载或推理失败：{type(e).__name__}: {e}", ["确认已安装 torch", "告知用户暂时无法判断语种"]),
                       "exec_error", started)

    lang, conf = top[0]
    notes = ["只支持 ar/en/es/hi/ja/pt/ru/zh 八种；法语、德语等不在表里的语言会被强行归到最像的一类，置信度也可能很高。",
             "只判断语种，不翻译。"]
    if n_chars > _MODEL.maxlen:
        notes.append(f"文本超过 {_MODEL.maxlen} 个字符，只用了前 {_MODEL.maxlen} 个。")
    if conf < 0.6:
        notes.append("置信度偏低：可能是短文本、混合语种或不支持的语言。")
    others = []
    for lab, p in top[1:]:
        others.append(f"{lab} {p:.3f}")
    content = messages.ok_block("语种", f"{lang}（置信度 {conf:.3f}）",
                                items=["次选：" + " | ".join(others), f"判断依据：{n_chars} 个字符"],
                                source="本地字符级 RNN 分类器 langid_rnn_v8.pt（CPU，无网络）", note="\n".join(notes))
    return _result(True, content, None, started, {"lang": lang, "confidence": round(conf, 4), "top3": top})


if __name__ == "__main__":
    import sys
    print(detect_language(" ".join(sys.argv[1:]) or "Hello world")["content"])
