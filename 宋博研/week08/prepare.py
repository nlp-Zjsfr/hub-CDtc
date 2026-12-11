"""
准备数据与基座模型（只需运行一次，联网）。

  python prepare.py

做三件事，全部写进本目录（homework/）：
  1. 下载 LCQMC（C-MTEB 整理的 parquet 版）→ data/lcqmc/{train,validation,test}.jsonl
     字段统一成 {"sentence1", "sentence2", "label"}，label=1 同义、0 不同义
  2. 下载基座模型 hfl/rbt6（6 层 RoBERTa-wwm-ext 中文）→ pretrained/rbt6/
  3. 把 pytorch_model.bin 转成 model.safetensors
     原因：transformers ≥ 4.50 在 torch < 2.6 时拒绝加载 .bin（CVE-2025-32434），
     而 hfl 官方仓库只提供 .bin。这里用 torch.load(weights_only=True) 读一次，只保留
     编码器权重（丢弃 MLM 预测头 cls.*，本任务用不到），存成 safetensors。

镜像：默认从 https://hf-mirror.com 下载；能直连 HuggingFace 的话：
  HF_ENDPOINT=https://huggingface.co python prepare.py
"""

import json
import os
import sys
import urllib.request
from pathlib import Path

HW_ROOT = Path(__file__).resolve().parent
ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")

DATASET_REPO = "C-MTEB/LCQMC"
MODEL_REPO = "hfl/rbt6"
MODEL_FILES = ["config.json", "vocab.txt", "tokenizer.json", "tokenizer_config.json",
               "special_tokens_map.json", "pytorch_model.bin"]

DATA_DIR = HW_ROOT / "data" / "lcqmc"
MODEL_DIR = HW_ROOT / "pretrained" / "rbt6"


HEADERS = {"User-Agent": "Mozilla/5.0 (homework-prepare)"}   # 不带 UA 时镜像的 CDN 跳转会返回 403


def open_url(url, timeout):
    return urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=timeout)


def fetch(url, dest: Path):
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  已存在，跳过：{dest.relative_to(HW_ROOT)}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  下载 {url}")
    with open_url(url, 120) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r    {done / 1e6:7.1f} / {total / 1e6:.1f} MB", end="", flush=True)
        print()
    tmp.rename(dest)


def list_repo(kind, repo, path=""):
    url = f"{ENDPOINT}/api/{kind}/{repo}/tree/main/{path}".rstrip("/")
    with open_url(url, 60) as r:
        return [x["path"] for x in json.load(r) if x["type"] == "file"]


def prepare_data():
    print("[1/3] 数据集 LCQMC")
    try:
        import pandas as pd
    except ImportError:
        sys.exit("需要 pandas 与 pyarrow：pip install pandas pyarrow")
    raw_dir = HW_ROOT / "data" / "raw"
    for path in list_repo("datasets", DATASET_REPO, "data"):
        split = Path(path).name.split("-")[0]               # train / validation / test
        parquet = raw_dir / f"{split}.parquet"
        fetch(f"{ENDPOINT}/datasets/{DATASET_REPO}/resolve/main/{path}", parquet)
        out = DATA_DIR / f"{split}.jsonl"
        df = pd.read_parquet(parquet)
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            for s1, s2, y in zip(df["sentence1"], df["sentence2"], df["score"]):
                f.write(json.dumps({"sentence1": s1, "sentence2": s2, "label": int(y)},
                                   ensure_ascii=False) + "\n")
        print(f"  → {out.relative_to(HW_ROOT)}：{len(df):,} 条，正例 {df['score'].mean():.1%}")


def prepare_model():
    print(f"[2/3] 基座模型 {MODEL_REPO}")
    for name in MODEL_FILES:
        fetch(f"{ENDPOINT}/{MODEL_REPO}/resolve/main/{name}", MODEL_DIR / name)

    print("[3/3] 转换为 safetensors")
    st = MODEL_DIR / "model.safetensors"
    if st.exists():
        print(f"  已存在，跳过：{st.relative_to(HW_ROOT)}")
        return
    import torch
    from safetensors.torch import save_file
    sd = torch.load(MODEL_DIR / "pytorch_model.bin", map_location="cpu", weights_only=True)
    keep = {k: v.clone().contiguous() for k, v in sd.items() if not k.startswith("cls.")}
    save_file(keep, str(st), metadata={"format": "pt"})
    (MODEL_DIR / "pytorch_model.bin").unlink()               # 避免加载时又去找 .bin
    print(f"  → {st.relative_to(HW_ROOT)}：保留 {len(keep)} 个张量（丢弃 {len(sd) - len(keep)} 个 MLM 头参数）")


if __name__ == "__main__":
    print(f"镜像：{ENDPOINT}")
    prepare_data()
    prepare_model()
    print("\n完成。冒烟测试：bash smoke_test.sh")
