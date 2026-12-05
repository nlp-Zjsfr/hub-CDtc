# Bi-Encoder / Cross-Encoder 实验报告

日期：2026-12-05（Asia/Shanghai）。

已直接部署到 `E:\AI课程\hub-CDtc\张锦泽\week08\biencoder_crossencoder_homework`，完成语法检查、15 项离线测试、完整 LCQMC 下载和读回、两种模型各 8 步 GPU 训练，以及关闭联网后的 checkpoint 重新加载和结果核对。未运行完整长训练。下面的数据是本次真实 smoke test 的记录，不是完整 LCQMC 基准结果。

## 本机环境

| 项目 | 实测环境 |
|---|---|
| 操作系统 | Windows 11，64 位 |
| GPU | NVIDIA GeForce RTX 5070，12 GB 显存 |
| Python | 3.12.15 |
| PyTorch / CUDA | 2.13.0+cu132 / 13.2 |
| Transformers | 4.55.0 |
| Datasets | 4.8.5 |
| Hugging Face Hub | 0.36.2 |

项目 `.venv` 复用现有 py312 环境中的 PyTorch，新增的数据准备依赖安装在本项目环境中，没有升级或卸载共享环境的包。精确解释器路径、版本见 `runs/verification/environment.json`。

## 数据和运行参数

已下载固定版本 `17f9b096f80380fce5ed12a9be8be7784b337daf` 的 C-MTEB/LCQMC，将其 `sentence1 / sentence2 / score` 转换为 `sentence1 / sentence2 / label`。三个 TSV 全部重新读回并核对 SHA-256。

| 划分 | 完整 TSV 条数 | 正例数 | 本次抽样条数 |
|---|---:|---:|---:|
| train | 238,766 | 138,574 | 64 |
| validation | 8,802 | 4,402 | 32 |
| test | 12,500 | 6,250 | 32 |

教学样本另存于 `data/` 根目录，未混入本次 LCQMC 实验。两种模型用同一随机种子抽取相同子集，CSV 中 train、validation、test 的数据指纹分别一致。

| 参数 | 本次设置 |
|---|---|
| 预训练模型 | uer/chinese_roberta_L-2_H-128 |
| 模型版本 | 151f4204cbb5784c4126a89a94ef0bb044273ac0 |
| 随机种子 | 42 |
| 优化器 / 学习率 | AdamW / 2e-5 |
| batch size | 8 |
| 最大长度 | 64（Bi-Encoder 每句；Cross-Encoder 整个句对） |
| epoch / 全程更新上限 | 1 / 每个模型最多 8 步 |
| 实际更新 | Bi-Encoder 8 步；Cross-Encoder 8 步 |
| 设备 | CUDA |

实际命令：

```powershell
.\.venv\Scripts\python.exe run_comparison.py --model-name uer/chinese_roberta_L-2_H-128 --revision 151f4204cbb5784c4126a89a94ef0bb044273ac0 --data-dir data/lcqmc --output-dir runs/lcqmc_smoke --epochs 1 --batch-size 8 --max-length 64 --limit-train 64 --limit-eval 32 --max-steps 8 --device cuda
```

## 实验设计

Bi-Encoder 共享编码器权重，分别计算两句话的 masked mean 句向量，L2 归一化后取余弦相似度，以 MSE 拟合标签 0/1。Cross-Encoder 联合编码句对，以两类交叉熵训练分类头。两者使用相同数据划分、基础模型、随机种子、batch size 和最大长度。

仅用验证集调整分类阈值和选择最佳 checkpoint。最终测试前从磁盘重新加载最佳权重，测试集不参与模型选择。指标包括 accuracy、precision、recall、F1；计时包含逐句对分词、padding、设备传输和前向计算。

## 实测结果

以下为从最佳 checkpoint 重新加载后，对固定的 32 条测试样本所得结果。指标不是百分数。

| 模型 | Accuracy | Precision | Recall | F1 | 验证集选定阈值 |
|---|---:|---:|---:|---:|---:|
| Bi-Encoder | 0.562500 | 0.500000 | 0.357143 | 0.416667 | 0.976368487 |
| Cross-Encoder | 0.500000 | 0.466667 | 1.000000 | 0.636364 | 0.496390194 |

| 模型 | TP | FP | TN | FN | 测试 loss | 32 对句子耗时 | 句对/秒 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bi-Encoder | 5 | 5 | 13 | 9 | 0.514142（MSE） | 0.045226 秒 | 707.55 |
| Cross-Encoder | 14 | 16 | 2 | 0 | 0.692611（交叉熵） | 0.027064 秒 | 1182.37 |

验证集 F1 分别为 0.750000 和 0.511628，两者都选择第 1 个 epoch、第 8 步的 checkpoint。训练、验证及保存合计耗时分别为 0.946486 秒和 0.240483 秒，不含首次模型下载和初始化，也不含最终测试。这些极短耗时受硬件预热和进程开销影响，不适合作为正式性能排名。

本次 Cross-Encoder 召回率高，但 32 条测试样本中有 16 个假阳性；只训练 8 步的分类头尚不充分。Bi-Encoder 的阈值较高，测试中漏掉 9 个正例。不能据此推断完整训练后哪种架构更优，也不能把两种定义不同的 loss 直接横向比较。

## 验证证据

| 检查 | 实际结果 |
|---|---|
| Python 语法 | 6 个项目脚本与 2 个测试脚本全部通过 |
| 单元及离线集成测试 | 15 项全部通过；无失败、无跳过 |
| TSV | 真正 Tab、UTF-8 BOM、带/无表头及含引号文本均正确读写；非法数据报错 |
| 标签与字段 | LCQMC score 映射正确；拒绝 0.7、2、空值等错误标签；缺少验证集时拒绝用 test 替代 |
| 指标 | 人工已知混淆矩阵、零除边界、阈值最优值及同分处理通过 |
| padding | 左右句不同长度、pair 截断、attention mask、单个尾样本及 masked pooling 一致性通过 |
| 训练限制 | 离线测试验证跨 epoch 的全局步数上限；真实 GPU 实验两个模型各 8 步 |
| checkpoint | 两种模型均保存 safetensors、分词器和阈值；关闭联网后可重载 |
| 重载一致性 | 首次与离线重载后的 accuracy、precision、recall、F1、loss、阈值和混淆矩阵完全一致 |
| CSV | 恰有两个模型；与各自 metrics.json 数值一致；训练/验证/测试指纹一致 |
| 防覆盖 | 已有输出目录及 CSV 拒绝覆盖；原桌面脚本保留；仓库变更仅新增本人 week08 |

验证命令包括 `python -m compileall`、`python -m unittest discover -s tests -v`、上述限步训练，以及设置 `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1` 后的 `run_comparison.py --eval-only --local-files-only`。离线复核未再次训练。

本地证据文件：

- `runs/lcqmc_smoke/comparison.csv`：首次最终测试汇总。
- `runs/lcqmc_smoke/comparison_eval.csv`：关闭联网后的重新评估汇总。
- `runs/lcqmc_smoke/{biencoder,crossencoder}/`：各自的 history、metrics 和 checkpoint。
- `data/lcqmc/manifest.json`：完整数据来源、字段、数量和文件哈希。
- `runs/verification/unit_tests.log`、`prepare_data.log`、`lcqmc_smoke.log`、`offline_reload.log`。
- `runs/verification/validation_summary.json`：实际检查结果和完整指标。

## 修复依据

目标 week08 目录在接管时为空。桌面 `install_week08.ps1` 内的 Base64 数据共 10,642 个字符，长度不是 4 的倍数；尝试补齐尾部填充后仍无法读取为 ZIP，因此保留旧文件并新建项目，没有执行该脚本。未发现需要覆盖的现有项目或临时 week08 ZIP。

实现已检查真正 Tab 字符、LCQMC 的 score 标签映射、严格二元标签校验、三个独立数据划分、动态 padding、忽略 padding 的平均池化、最后一个不足 batch 的样本、最佳 checkpoint 保存与离线重新加载、限步训练和两行 CSV 汇总。

## 解释边界

Bi-Encoder 可以离线编码候选文本，适合检索召回；Cross-Encoder 能在 Transformer 内让句对直接交互，适合候选重排。实际精度排名需要充分训练后再比较。本文的逐句对计时未启用候选向量缓存，Bi-Encoder 每批进行两次独立编码，不能直接代表检索系统的端到端速度。

未执行完整 BERT-base 长训练、多随机种子重复实验或大规模检索速度测试，也没有给这些项目填入虚构结果。正式实验命令已写入 README，须在决定进行长训练后手动运行。

数据来源：[C-MTEB/LCQMC](https://huggingface.co/datasets/C-MTEB/LCQMC)。小规模模型来源：[UER Chinese RoBERTa Tiny](https://huggingface.co/uer/chinese_roberta_L-2_H-128)。
