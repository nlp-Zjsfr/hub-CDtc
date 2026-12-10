import sys
import torch
from pathlib import Path
from transformers import BertTokenizer

root = Path(__file__).parent / ".." / ".."  / ".." / "第七周 抽取任务" / "code"
sys.path.append(str(root.resolve()))

print(root)

from common.models import build_model, predict_char_tags
from data import (
    BioDataset, collate_bio,
    load_enums, decode_bio_spans, spans_to_event
)

# ================= 配置区，和你脚本对齐 =================
CKPT_DIR = Path("./checkpoints")
DATA_DIR = Path("./data")
BERT_MODEL_DIR = Path("./bert")

def resolve_model_path(name: str):
    return BERT_MODEL_DIR / name
# ========================================================

class _A:
    pass

class LossEventExtractor:
    def __init__(self, ckpt_name: str = "bert_crf_256.pt", device: str = ""):
        self.ckpt_path = CKPT_DIR / ckpt_name
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        ckpt = torch.load(self.ckpt_path, map_location=self.device, weights_only=False)
        self.label_scheme = ckpt["label_scheme"]
        self.id2label = ckpt["id2label"]
        self.train_args = ckpt["args"]

        a = _A()
        for k, v in self.train_args.items():
            setattr(a, k, v)
        a.hard_constraint = False
        a.bert_path = self.train_args.get("bert_path") or str(resolve_model_path(BERT_MODEL_DIR))

        self.model = build_model(a, self.label_scheme).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

        self.tokenizer = BertTokenizer.from_pretrained(a.bert_path)
        self.max_len = self.train_args.get("max_len", 256)
        self.enums = load_enums(DATA_DIR / "event_schema.json")

        print(f"✅ 加载完成：{ckpt_name}")

    def predict_one(self, text: str):
        """
        输入单条金融文本，返回事件结构，包含你关心的字段：
        公司名称、披露时间、财报周期、净亏损、亏损变化
        """
        # 构造一行假 row，适配你的 Dataset 接口
        row = {"text": text}
        ds = BioDataset([row], self.tokenizer, self.label_scheme, self.max_len)
        loader = torch.utils.data.DataLoader(
            ds,
            batch_size=1,
            shuffle=False,
            num_workers=0,
            collate_fn=collate_bio
        )

        with torch.no_grad():
            tags, _ = predict_char_tags(self.model, loader, self.id2label, self.device)

        tag_seq = tags[0]
        spans = decode_bio_spans(tag_seq)
        event = spans_to_event(spans, text, enums=self.enums)
        return event


if __name__ == "__main__":
    # 切换三个 ckpt 直接改名字：bert_crf_256.pt / bert_linear_256.pt / bilstm_crf.pt
    extractor = LossEventExtractor("bert_crf_256.pt")

    sample_text = "某公司于2026年10月28日披露三季报，财报周期为2026年第三季度，本期净亏损2.3亿元，同比亏损扩大15%。"
    res = extractor.predict_one(sample_text)
    print(res)