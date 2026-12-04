# 汇总表（由 aggregate.py 自动生成）

## 最优 epoch 的验证集指标

| 数据集 | 方法 | 最优epoch | Acc | F1(weighted) | F1(正例) | 阈值 | 训练耗时(s) |
|---|---|---:|---:|---:|---:|---:|---:|
| LCQMC(30k 采样训练) | BiEncoder-Cosine | 3 | 0.7351 | 0.7339 | 0.7517 | 0.84 | 179 |
| LCQMC(30k 采样训练) | BiEncoder-Triplet | 3 | 0.7136 | 0.7136 | 0.7121 | 0.87 | 143 |
| LCQMC(30k 采样训练) | CrossEncoder | 3 | 0.7968 | 0.7963 | 0.8062 | - | 133 |
| BQ Corpus(10k 采样训练) | BiEncoder-Cosine | 3 | 0.7727 | 0.7726 | 0.7787 | 0.67 | 81 |
| BQ Corpus(10k 采样训练) | BiEncoder-Triplet | 3 | 0.7495 | 0.7495 | 0.7541 | 0.64 | 57 |
| BQ Corpus(10k 采样训练) | CrossEncoder | 3 | 0.7839 | 0.7838 | 0.7799 | - | 56 |
| AFQMC(34k，课程日志) | BiEncoder-Cosine | 见日志 | 0.6830 | 0.6685 | 0.4144 | - | - |
| AFQMC(34k，课程日志) | BiEncoder-Triplet | 见日志 | 0.6571 | 0.6581 | 0.4527 | - | - |
| AFQMC(34k，课程日志) | CrossEncoder | 见日志 | 0.6863 | 0.6620 | 0.3760 | - | - |

## 每个 epoch 的 F1(weighted)

| 数据集 | 方法 | epoch1 / 2 / 3 |
|---|---|---|
| LCQMC(30k 采样训练) | BiEncoder-Cosine | 0.7297 / 0.7307 / 0.7339 |
| LCQMC(30k 采样训练) | BiEncoder-Triplet | 0.7006 / 0.7130 / 0.7136 |
| LCQMC(30k 采样训练) | CrossEncoder | 0.7755 / 0.7902 / 0.7963 |
| BQ Corpus(10k 采样训练) | BiEncoder-Cosine | 0.7439 / 0.7643 / 0.7726 |
| BQ Corpus(10k 采样训练) | BiEncoder-Triplet | 0.7160 / 0.7459 / 0.7495 |
| BQ Corpus(10k 采样训练) | CrossEncoder | 0.7548 / 0.7801 / 0.7838 |
