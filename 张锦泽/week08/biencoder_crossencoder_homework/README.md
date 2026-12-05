# Bi-Encoder / Cross-Encoder 课程作业

任务：输入两条中文句子，预测它们是否语义匹配（0/1），比较双编码器与交叉编码器的效果和句对推理耗时。

2026-12-05 已在本机完成语法检查、15 项测试、真实 LCQMC 的 GPU 限步训练、离线 checkpoint 评估及 CSV 核对。完整长训练未运行；实际结果见 `experiment_report.md`。

## 文件结构

```text
biencoder_crossencoder_homework/
├── common.py                # TSV、指标、动态 padding、共享训练/评估流程
├── biencoder_model.py       # 独立编码、masked mean pooling、余弦相似度
├── train_biencoder.py       # Bi-Encoder 入口
├── train_crossencoder.py    # Cross-Encoder 入口
├── prepare_data.py          # LCQMC 下载、字段适配、数据清单
├── run_comparison.py        # 同条件比较并生成 CSV
├── requirements.txt
├── README.md
├── experiment_report.md
├── data/
│   ├── README.md
│   ├── train.tsv            # 人工教学样本 16 条
│   ├── validation.tsv       # 人工教学样本 6 条
│   └── test.tsv             # 人工教学样本 6 条
└── tests/                   # 标准库 unittest，包含离线小模型集成测试
```

运行后还会生成 `data/lcqmc/`、`.cache/`、`.venv/`、`runs/`。它们已被 `.gitignore` 排除，避免提交大型模型、完整数据和本机环境。实验结论与实际验证记录见 `experiment_report.md`。

## 两种方法

| 项目 | Bi-Encoder | Cross-Encoder |
|---|---|---|
| 输入 | 两句话分别经过同一个 Transformer | 将句对组成一次 Transformer 输入 |
| 交互 | 句向量形成后计算相似度 | Transformer 内部直接进行句间注意力交互 |
| 输出 | masked mean pooling 后 L2 归一化，计算余弦相似度 | 两类 logits，softmax 后取匹配类概率 |
| 训练目标 | MSE：让余弦分数接近标签 0/1 | CrossEntropyLoss：直接使用原始 logits 和整数标签 |
| 常见用途 | 候选文本可预编码，适合检索召回 | 每个句对重新编码，适合候选重排 |

两者都在验证集上选取 F1 最大的阈值；相同 F1 时比较 accuracy，再优先接近 0.5 的阈值。每个 epoch 用验证集 F1/accuracy 选择最佳 checkpoint。测试集不参与训练、阈值选择或最佳 epoch 选择。最终测试会从磁盘重新加载最佳模型、分词器、阈值和长度设置。

Bi-Encoder 的两侧分别按各自 batch 的最长句子 padding；Cross-Encoder 对句对整体 padding。`attention_mask` 排除补齐位置，句向量平均池化不会计入 padding。两个脚本均保留最后不足一个 batch 的样本，并按实际样本数加权计算 loss。

## 在本机运行

以下命令在 PowerShell 中执行：

```powershell
Set-Location 'E:\AI课程\hub-CDtc\张锦泽\week08\biencoder_crossencoder_homework'
$py = '.\.venv\Scripts\python.exe'
```

本机验证环境使用独立 `.venv`，复用已有 `E:\Miniconda\envs\py312` 的 PyTorch/CUDA 组件，新增依赖安装在项目环境中。复制到其他机器后需要重新建立环境，不要直接搬运 `.venv`。

如果从源码重新安装，可在装有合适 PyTorch 的 Python 3.10+ 环境中执行：

```powershell
python -m venv .venv --system-site-packages
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 1. 语法及离线测试

```powershell
& $py -m compileall -q common.py biencoder_model.py train_biencoder.py train_crossencoder.py prepare_data.py run_comparison.py tests
& $py -m unittest discover -s tests -v
```

离线测试自己创建随机初始化的微型 BERT，只检查实现正确性，不下载模型，也不将这些随机权重的结果当作实验效果。

### 2. 下载与准备 LCQMC

```powershell
& $py prepare_data.py --output-dir data/lcqmc
```

默认下载固定版本的 [C-MTEB/LCQMC](https://huggingface.co/datasets/C-MTEB/LCQMC)，适配其 `sentence1 / sentence2 / score` 字段。源数据列名、划分、样本数和文件哈希记录在 `data/lcqmc/manifest.json`。网络首次下载需要时间，之后可复用缓存。目录已有数据时无需再次准备；脚本会拒绝覆盖非空目录。

需要只导出小样本时，另选新目录：

```powershell
& $py prepare_data.py --output-dir data/lcqmc_small --limit-train 64 --limit-validation 32 --limit-test 32
```

### 3. 有明确上限的 GPU 冒烟测试

```powershell
& $py run_comparison.py --model-name uer/chinese_roberta_L-2_H-128 --revision 151f4204cbb5784c4126a89a94ef0bb044273ac0 --data-dir data/lcqmc --output-dir runs/lcqmc_smoke_new --epochs 1 --batch-size 8 --max-length 64 --limit-train 64 --limit-eval 32 --max-steps 8 --device cuda
```

这里使用 [UER 的小型中文预训练模型](https://huggingface.co/uer/chinese_roberta_L-2_H-128)，固定种子为 42。两个模型分别最多更新 8 步，验证集/测试集各取 32 条，不能用结果推断完整训练后的排名。没有 CUDA 时改为 `--device cpu`。

`--max-steps` 是所有 epoch 合计的硬上限，`--limit-train` 限制训练样本数，`--limit-eval` 分别限制验证和测试样本数；这些参数设为 0 才表示不限制。每个模型的输出目录必须为空；重复实验使用新的目录名。

### 4. 单独训练和重新加载

```powershell
& $py train_biencoder.py --model-name uer/chinese_roberta_L-2_H-128 --data-dir data --output-dir runs/bi_demo --epochs 1 --max-steps 2 --device cpu
& $py train_crossencoder.py --model-name uer/chinese_roberta_L-2_H-128 --data-dir data --output-dir runs/cross_demo --epochs 1 --max-steps 2 --device cpu
```

例如重新评估已经完成的 LCQMC 冒烟测试（本次已执行，生成的 `comparison_eval.csv` 已保留）：

```powershell
& $py run_comparison.py --eval-only --data-dir data/lcqmc --output-dir runs/lcqmc_smoke --batch-size 8 --limit-eval 32 --device cuda --local-files-only
```

`--eval-only` 从输出目录的 checkpoint 加载模型，不访问原始预训练模型仓库，不训练。单独训练入口也支持这个参数；它只向终端输出新指标，保留原 `metrics.json`。比较入口另写 `comparison_eval.csv`，若该文件已存在则拒绝覆盖。checkpoint 包含推理所需内容，不包含优化器状态；本项目没有实现中断训练的精确续训。

如需再次核对已交付的模型，可以只使用单模型入口，结果输出到终端，不产生 CSV 冲突：

```powershell
& $py train_biencoder.py --eval-only --data-dir data/lcqmc --output-dir runs/lcqmc_smoke/biencoder --batch-size 8 --limit-eval 32 --device cuda --local-files-only
& $py train_crossencoder.py --eval-only --data-dir data/lcqmc --output-dir runs/lcqmc_smoke/crossencoder --batch-size 8 --limit-eval 32 --device cuda --local-files-only
```

### 5. 完整实验命令（本次没有自动运行）

```powershell
& $py run_comparison.py --model-name google-bert/bert-base-chinese --data-dir data/lcqmc --output-dir runs/lcqmc_full --epochs 3 --batch-size 16 --max-length 128 --learning-rate 2e-5 --device cuda
```

这是完整长训练命令，只有决定进行完整实验后才手动运行。显存不足可减小 batch size。首次使用该模型需要额外下载。

## 结果怎么看

- `runs/<实验名>/comparison.csv`：两个模型在同一测试子集上的 accuracy、precision、recall、F1、混淆矩阵计数、耗时与吞吐量；UTF-8 BOM 方便 Windows Excel 读取。
- `biencoder/metrics.json`、`crossencoder/metrics.json`：测试指标、数据指纹、设备、样本数和 checkpoint 路径。
- 各自 `history.json`：每轮训练 loss 和验证结果；不记录逐轮测试结果。
- 各自 `checkpoint/`：最佳权重、分词器和 `training_state.json`；Bi-Encoder 的编码器权重位于其 `encoder/` 子目录。
- `runs/verification/`：本次数据准备、单元测试、GPU smoke test、离线加载日志和环境版本记录；`validation_summary.json` 汇总实际核对结果。

推理计时先预热，并在 CUDA 上同步。统计的是逐句对分词、padding、数据传输和模型前向，不含权重加载，不包含 Bi-Encoder 预编码语料库的检索加速。`fit_seconds` 包含训练、验证和保存 checkpoint，不含模型初始化与最终测试。两种训练损失的定义不同，不能直接用 loss 数值判断谁更好。极小测试集上的吞吐量容易受启动和系统负载影响。

## 安全与可复现

原桌面安装脚本没有被执行或改写。项目和输出目录都拒绝盲目覆盖；模型采用 Hugging Face `save_pretrained` 保存，Bi-Encoder 使用 safetensors。数据准备固定数据版本，实验记录随机种子和数据指纹。首次从基础模型创建 Cross-Encoder 时，分类头会随机初始化；这是需要进行下游训练的正常情况。

实现参考：[动态 padding 与截断](https://huggingface.co/docs/transformers/pad_truncation)、[模型保存与加载](https://huggingface.co/docs/transformers/main_classes/model)。
