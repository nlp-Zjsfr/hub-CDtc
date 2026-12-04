# Week08 作业：三种匹配方法搬到 LCQMC / BQ Corpus

## 做了什么
**只换数据集、不换配方**：把课上的 BiEncoder+Cosine、BiEncoder+Triplet、CrossEncoder 原样跑在 LCQMC、BQ 两个新数据集上，和课上的 AFQMC 对照。
- 训练代码：`src/` 是课程代码原样复制（一行没改）；`run_experiments.py` 只负责把数据/输出路径指到当前数据集并依次调用三个方法。
- 超参与课上 AFQMC 实验一致：bert-base-chinese 取前 4 层、3 epoch、batch 32、lr 2e-5、margin 0.3、mean 池化、seed 42。
- 汇总：`python aggregate.py` → `results_table.md`（解析 `outputs/run_<数据集>.log`）。

## 数据说明
课程包里 LCQMC、BQ 只提供了采样训练集（LCQMC 30,000 / BQ 10,000，全量分别为 238,766 / 68,960），所以结果是小训练量下的结果。

## 结果（验证集，最优 epoch；Cosine/Triplet 阈值在验证集上搜）
| 数据集 | 训练量 | Cosine F1w | Triplet F1w | Cross F1w | 冠军 |
|---|---:|---:|---:|---:|---|
| LCQMC | 30k | 0.7339 | 0.7136 | **0.7963** | Cross |
| BQ | 10k | 0.7726 | 0.7495 | **0.7838** | Cross |
| AFQMC（课程日志） | 34k | 0.6685 | 0.6581 | 0.6620 | Cosine |

三个数据集上的 Acc / F1(正例) / 阈值 / 每 epoch 曲线见 `results_table.md`。LCQMC、BQ 的三种方法 3 个 epoch 的 F1 都在单调上升。

## 结论
- **CrossEncoder 在 LCQMC、BQ 上都是第一**（0.7963 / 0.7838），在训练数据较多、正负较均衡时，全层交互的优势明显。
- **Triplet 在两个数据集上都不如 Cosine**（0.7136 vs 0.7339；0.7495 vs 0.7726）。Triplet 的三元组数量约等于正例数，训练量更少；推测数据量更大时才会追上，但我没有用全量数据验证。
- **Cross 没有出现 AFQMC 上的第一轮塌陷**：这两个数据集正负样本接近 1:1，Cross 第 1 个 epoch 的 F1(正例) 已经正常（0.79 / 0.75）。原因（类别均衡）是合理解释，但我没做对照实验证实。
- **阈值每个数据集、每个模型都不同**（Cosine 0.84 / 0.67，Triplet 0.87 / 0.64），换数据集必须重新搜阈值。

## 局限
- 单个种子（42），差距在 1 个点以内的不要当结论（例如 BQ 上 Cross 0.7838 vs Cosine 0.7726）。
- 阈值与指标都在同一个验证集上，略乐观（test 标签在 AFQMC 上缺失，这里沿用同一口径）。
- 没做 BM25 基线、跨域迁移（LCQMC 训练 → AFQMC 评测）、难负样本、Bi→Cross 联合链路等其他方向。
- 训练日志文件 `*_train.json` 被后一个数据集覆盖，所以汇总改为解析控制台日志；原始控制台日志在 `outputs/run_*.log`。

## 复现
BERT 权重放在 `D:\AILearn\pretrain_models\bert-base-chinese`（脚本会向上逐级查找 `pretrain_models/`）。
```powershell
D:\app\miniconda3\envs\py312\python.exe -X utf8 run_experiments.py --dataset bq_corpus
D:\app\miniconda3\envs\py312\python.exe -X utf8 run_experiments.py --dataset lcqmc
D:\app\miniconda3\envs\py312\python.exe -X utf8 aggregate.py
```
