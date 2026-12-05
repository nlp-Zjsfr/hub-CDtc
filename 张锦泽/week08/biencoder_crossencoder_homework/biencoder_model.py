"""共享权重的双编码器：masked mean pooling + L2 归一化 + 余弦相似度。"""

import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel


class BiEncoder(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def encode(self, inputs):
        hidden = self.encoder(**inputs).last_hidden_state
        mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        return F.normalize(pooled, p=2, dim=-1)

    def forward(self, left, right):
        # 两句话分别编码，使用同一个 encoder；padding 不参与平均池化。
        return (self.encode(left) * self.encode(right)).sum(dim=-1)

    def save_pretrained(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.encoder.save_pretrained(directory / "encoder", safe_serialization=True)
        (directory / "biencoder_config.json").write_text(
            json.dumps({"format_version": 1, "pooling": "masked_mean", "normalize": True}, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def from_pretrained(cls, source, **kwargs):
        directory = Path(source)
        config_path = directory / "biencoder_config.json"
        if config_path.is_file():
            config = json.loads(config_path.read_text(encoding="utf-8"))
            if config != {"format_version": 1, "pooling": "masked_mean", "normalize": True}:
                raise ValueError(f"不支持的 Bi-Encoder checkpoint 配置：{config}")
            return cls(AutoModel.from_pretrained(directory / "encoder", **kwargs))
        return cls(AutoModel.from_pretrained(source, **kwargs))
