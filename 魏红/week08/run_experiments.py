# coding: utf-8
"""
Week08 作业：把课上的三种 BERT 匹配方法，原样搬到 LCQMC / BQ 两个新数据集上跑。

三种方法：BiEncoder+CosineEmbeddingLoss、BiEncoder+TripletLoss、CrossEncoder。
思路：只换数据集、不换配方，数字才能横向比较。
训练代码全部复用 src/（从课程代码原样复制，一行没改）；这个脚本只做两件事：
    1. 把 src 里各训练模块的 DATA_DIR / OUTPUT_DIR 等路径指到当前数据集；
    2. 依次调用三个方法的 main()。

用法：
    python run_experiments.py --dataset lcqmc
    python run_experiments.py --dataset bq_corpus --epochs 3
    python run_experiments.py --dataset lcqmc --skip triplet
产物：outputs/<dataset>/{checkpoints,logs}
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import importlib
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "src"
sys.path.insert(0, str(SRC))


class DatasetRun:
    """一个数据集 + 一套超参 → 依次跑三种方法。"""

    def __init__(self, dataset, common_args):
        self.data_dir = HERE / "data" / dataset
        self.out_dir = HERE / "outputs" / dataset
        self.common_args = common_args

    def _patch_paths(self, module):
        module.DATA_DIR = self.data_dir
        module.OUTPUT_DIR = self.out_dir
        module.CKPT_DIR = self.out_dir / "checkpoints"
        module.LOG_DIR = self.out_dir / "logs"

    def _run(self, label, module_name, extra_args):
        print(f"\n{'=' * 60}\n[{label}] 开始 -> {self.data_dir.name}\n{'=' * 60}", flush=True)
        started = time.time()
        # 训练脚本的 parse_args 读 sys.argv，所以每次重置
        sys.argv = [module_name] + self.common_args + extra_args + ["--data_dir", str(self.data_dir)]
        if module_name in sys.modules:
            module = importlib.reload(sys.modules[module_name])
        else:
            module = importlib.import_module(module_name)
        self._patch_paths(module)
        module.main()
        print(f"[{label}] 完成，耗时 {time.time() - started:.0f}s", flush=True)

    def run_cosine(self):
        self._run("BiEncoder Cosine", "biencoder.train", ["--loss", "cosine"])

    def run_triplet(self):
        self._run("BiEncoder Triplet", "biencoder.train", ["--loss", "triplet"])

    def run_cross(self):
        self._run("CrossEncoder", "crossencoder.train", [])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["lcqmc", "bq_corpus"])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_hidden_layers", type=int, default=4)
    parser.add_argument("--skip", nargs="*", default=[], choices=["cosine", "triplet", "cross"])
    args = parser.parse_args()

    common = ["--epochs", str(args.epochs), "--batch_size", str(args.batch_size),
              "--num_hidden_layers", str(args.num_hidden_layers)]
    run = DatasetRun(args.dataset, common)
    t0 = time.time()
    if "cosine" not in args.skip:
        run.run_cosine()
    if "triplet" not in args.skip:
        run.run_triplet()
    if "cross" not in args.skip:
        run.run_cross()
    print(f"\n全部完成，总耗时 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
