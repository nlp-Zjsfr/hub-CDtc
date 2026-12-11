# coding: utf-8

import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATASETS = [("lcqmc", "LCQMC(30k 采样训练)"), ("bq_corpus", "BQ Corpus(10k 采样训练)")]
METHODS = [("biencoder_cosine", "BiEncoder-Cosine"), ("biencoder_triplet", "BiEncoder-Triplet"), ("crossencoder", "CrossEncoder")]
# AFQMC 参考行：课程自带日志 outputs/logs（同样 4 层、3 epoch），用于横向对照
AFQMC_REF = {"biencoder_cosine": (0.6830, 0.6685, 0.4144), "biencoder_triplet": (0.6571, 0.6581, 0.4527), "crossencoder": (0.6863, 0.6620, 0.3760)}


METHOD_LABELS = {"BiEncoder Cosine": "biencoder_cosine", "BiEncoder Triplet": "biencoder_triplet", "CrossEncoder": "crossencoder"}
EPOCH_RE = re.compile(r"Epoch (\d+)/\d+ \| train_loss=([\d.]+).*?val_acc=([\d.]+) val_f1=([\d.]+) val_f1_pos=([\d.]+)(?: threshold=([\d.]+))? \| (\d+)s")


class RunLog:
    """一个方法在一个数据集上的逐 epoch 记录（从 run_<dataset>.log 解析）。"""

    def __init__(self, epochs):
        self.epochs = epochs
        self.best = max(epochs, key=lambda e: e["val_f1_weighted"])
        self.data = {"best_epoch": self.best["epoch"], "train_elapsed_s": sum(e["time"] for e in epochs)}

    def f1_curve(self):
        parts = []
        for e in self.epochs:
            parts.append(f"{e['val_f1_weighted']:.4f}")
        return " / ".join(parts)


def parse_console(dataset):
    """run_experiments.py 的控制台输出里，三个方法依次出现；按 '[方法] 开始' 切段。"""
    path = HERE / "outputs" / f"run_{dataset}.log"
    text = path.read_text(encoding="utf-8").replace(chr(13), chr(10))
    result = {}
    current = None
    for line in text.splitlines():
        header = re.match(r"\[(.+?)\] 开始", line)
        if header:
            current = METHOD_LABELS[header.group(1)]
            result[current] = []
            continue
        m = EPOCH_RE.search(line)
        if m and current:
            result[current].append({"epoch": int(m.group(1)), "val_acc": float(m.group(3)), "val_f1_weighted": float(m.group(4)),
                                    "val_f1_pos": float(m.group(5)), "threshold": float(m.group(6)) if m.group(6) else None, "time": int(m.group(7))})
    return result


def load(dataset, method):
    epochs = parse_console(dataset).get(method)
    return RunLog(epochs) if epochs else None


def main():
    lines = ["# 汇总表（由 aggregate.py 自动生成）", ""]
    lines += ["## 最优 epoch 的验证集指标", "", "| 数据集 | 方法 | 最优epoch | Acc | F1(weighted) | F1(正例) | 阈值 | 训练耗时(s) |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for ds, ds_name in DATASETS:
        for m, m_name in METHODS:
            r = load(ds, m)
            if r is None:
                lines.append(f"| {ds_name} | {m_name} | (未跑) | | | | | |")
                continue
            b = r.best
            thr = b.get("threshold")
            lines.append(f"| {ds_name} | {m_name} | {r.data.get('best_epoch')} | {b['val_acc']:.4f} | {b['val_f1_weighted']:.4f} | {b['val_f1_pos']:.4f} | {'-' if thr is None else format(thr, '.2f')} | {r.data.get('train_elapsed_s')} |")
    for m, m_name in METHODS:
        acc, f1w, f1p = AFQMC_REF[m]
        lines.append(f"| AFQMC(34k，课程日志) | {m_name} | 见日志 | {acc:.4f} | {f1w:.4f} | {f1p:.4f} | - | - |")
    lines += ["", "## 每个 epoch 的 F1(weighted)", "", "| 数据集 | 方法 | epoch1 / 2 / 3 |", "|---|---|---|"]
    for ds, ds_name in DATASETS:
        for m, m_name in METHODS:
            r = load(ds, m)
            if r:
                lines.append(f"| {ds_name} | {m_name} | {r.f1_curve()} |")
    (HERE / "results_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
