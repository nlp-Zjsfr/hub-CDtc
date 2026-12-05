# 数据说明

本目录的 `train.tsv`、`validation.tsv`、`test.tsv` 是人工编写的教学样本，分别为 16、6、6 条。它们用于离线检查读取、padding 和训练流程，不是 LCQMC，不适合据此判断模型效果。

文件使用 UTF-8 编码，三列为 `sentence1`、`sentence2`、`label`，列间为真正的 Tab（字节 `09`）。标签 `1` 表示语义匹配，`0` 表示不匹配。读取器也支持无表头 TSV；错误列数、空句子、非法标签都会报出文件及行号，不会静默跳过。

运行 `prepare_data.py` 可将 [C-MTEB/LCQMC](https://huggingface.co/datasets/C-MTEB/LCQMC) 下载到单独的 `data/lcqmc` 目录。脚本将 `sentence1 / sentence2 / score` 映射成统一格式，保留原来的 train、validation、test 划分，不会把测试集用作验证集。固定数据版本为 `17f9b096f80380fce5ed12a9be8be7784b337daf`。

完整 LCQMC 划分预期为训练 238,766 条、验证 8,802 条、测试 12,500 条。每次准备数据还会保存 `manifest.json`，记录来源、列名、抽样种子、样本数、正例数及文件 SHA-256。输出目录非空时拒绝写入，请改用新目录。

自定义数据集可用 `--sentence1-key`、`--sentence2-key`、`--label-key` 同时指定三个列名；默认还支持 `sent1/sent2`、`text1/text2`、`text_a/text_b`、`question1/question2`、`query/title`，标签列支持 `label/score/labels/similarity`。必须存在三个数据划分；验证集名称允许 `validation/dev/valid`。
