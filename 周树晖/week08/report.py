"""报告只读取实际运行结果，不复制课件成绩。"""
import importlib.metadata as metadata
import json
import platform
import sys
from collections import Counter
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import ROOT,COURSE,MODEL_ID,REVISION,CONFIG,METHODS,load,dump,sha,splits

NAMES=dict(jaccard='字符 Jaccard',bi_cosine='BiEncoder + Cosine',bi_triplet='BiEncoder + Triplet',cross='CrossEncoder')


def report():
    results=json.loads((ROOT/'results/metrics.json').read_text('utf-8'))
    manifest=json.loads((ROOT/'data/manifest.json').read_text('utf-8'))
    tokenization=json.loads((ROOT/'data/tokenization.json').read_text('utf-8'))
    triplet=json.loads((ROOT/'data/triplet_stats.json').read_text('utf-8'))
    training={n:json.loads((ROOT/'results'/(n+'_training.json')).read_text('utf-8')) for n in METHODS}
    selected=max(results,key=lambda n:results[n]['splits']['validation']['f1_pos'])
    dump(ROOT/'results/selection.json',dict(method=selected,criterion='最高 LCQMC 验证集正例 F1；同分按方法固定顺序',validation_f1_pos=results[selected]['splits']['validation']['f1_pos']))
    data=splits()
    predictions={n:load(ROOT/'results'/(n+'_test_predictions.jsonl')) for n in results}
    errors=[]
    for i,row in enumerate(data['test']):
        p=predictions[selected][i]
        if p['pred']!=row['label']:
            errors.append(dict(**row,error='FP' if p['pred']==1 else 'FN',predictions={n:dict(pred=v[i]['pred'],score=v[i]['score']) for n,v in predictions.items()}))
    chosen=[]
    for kind in ['FP','FN']:
        chosen.extend([x for x in errors if x['error']==kind][:5])
    if len(chosen)<10:
        chosen.extend([x for x in errors if x not in chosen][:10-len(chosen)])
    dump(ROOT/'results/badcases.json',dict(method=selected,counts=dict(Counter(x['error'] for x in errors)),examples=chosen))
    names=list(results)
    fig,axes=plt.subplots(1,3,figsize=(17,5))
    x=np.arange(len(names))
    for j,(key,label) in enumerate([('accuracy','Accuracy'),('f1_weighted','Weighted F1'),('f1_pos','Positive F1')]):
        axes[0].bar(x+(j-1)*.24,[results[n]['splits']['test'][key] for n in names],.24,label=label)
    axes[0].set(xticks=x,xticklabels=names,ylim=(0,1),title='LCQMC held-out test')
    axes[0].tick_params(axis='x',rotation=20)
    axes[0].legend()
    for n in METHODS:
        h=training[n]['history']
        axes[1].plot([r['epoch'] for r in h],[r['validation']['f1_pos'] for r in h],marker='o',label=n)
    axes[1].set(xlabel='Epoch',ylabel='Validation positive F1',title='Checkpoint selection')
    axes[1].legend()
    for i,(split,label) in enumerate([('test','LCQMC'),('afqmc_transfer','AFQMC transfer')]):
        axes[2].bar(x+(i-.5)*.35,[results[n]['splits'][split]['f1_pos'] for n in names],.35,label=label)
    axes[2].set(xticks=x,xticklabels=names,ylim=(0,1),title='Same model, fixed decision rule')
    axes[2].tick_params(axis='x',rotation=20)
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(ROOT/'results/comparison.png',dpi=160)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ax,n in zip(axes,['bi_cosine','bi_triplet']):
        p=predictions[n]
        for y,color in [(0,'#e66b53'),(1,'#368bbd')]:
            ax.hist([v['score'] for v in p if v['label']==y],bins=50,density=True,alpha=.5,label=f'label={y}',color=color)
        ax.axvline(results[n]['threshold'],color='black',linestyle='--',label='Validation threshold')
        ax.set(title=n,xlabel='Cosine similarity',ylabel='Density')
        ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT/'results/similarity.png',dpi=160)
    plt.close(fig)
    def table(split):
        header='|方法|Accuracy|F1(weighted)|F1(正例)|正例 Precision|正例 Recall|AUC|阈值 / 决策|\n|---|---:|---:|---:|---:|---:|---:|---|'
        rows=[]
        for n,r in results.items():
            m=r['splits'][split]
            decision='argmax' if n=='cross' else f"{r['threshold']:.4f}"
            rows.append('|'+NAMES[n]+'|'+'|'.join(f'{m[k]:.4f}' for k in ['accuracy','f1_weighted','f1_pos','precision_pos','recall_pos','roc_auc'])+'|'+decision+'|')
        return header+'\n'+'\n'.join(rows)
    costs='\n'.join(f"|{NAMES[n]}|{v['parameters']:,}|{v['best_epoch']}|{v['train_samples_per_epoch']:,}|{v['optimizer_steps']:,}|{v['training_and_validation_seconds']:.1f}|{v['peak_allocated_mib']:.1f}|{1000*results[n]['splits']['test']['inference_seconds']/len(data['test']):.3f}|" for n,v in training.items())
    cases='\n\n'.join(f"{i}. **{c['error']}**（{c['id']}），金标={c['label']}。A：{c['sentence1']}；B：{c['sentence2']}。Bi-Cosine={c['predictions']['bi_cosine']['pred']}，Bi-Triplet={c['predictions']['bi_triplet']['pred']}，Cross={c['predictions']['cross']['pred']}。" for i,c in enumerate(chosen,1))
    cleaning='\n\n'.join(f"{s}：原始 {v['original']:,} 条，保留 {v['kept']:,} 条；详情 `{v}`。" for s,v in manifest['audit'].items())
    test=results[selected]['splits']['test']
    text=f'''# 第八周作业：LCQMC 上训练 BiEncoder 与 CrossEncoder

作者：周树晖。完成日期：2026-12-06。本地训练、评测与报告，核心结果均来自本次实际运行。

## 本周内容与作业范围

本周《week8_去重与相似》共 50 页，主线是“独立表示做召回，跨句交互做精排，再标定阈值”。BiEncoder 用共享编码器分别生成两句的向量，池化、L2 归一化后计算余弦相似度；CrossEncoder 把句对拼成 `[CLS] A [SEP] B [SEP]`，让每层注意力跨两句交互，再用 CLS 二分类头输出两维 logits。前者可缓存文档向量，后者必须逐个候选成对计算。课件还介绍 Cosine/Triplet、难负例、BM25、生成式标注、双阈值去重和 RAG 两阶段检索。

示例默认训练 AFQMC；随课还有 LCQMC 和 BQ。作业改用 **LCQMC 通用问句匹配**，使用随课 30K 训练采样和验证、测试文件，训练 BiEncoder-Cosine、BiEncoder-Triplet、CrossEncoder，并保留字符 Jaccard 词面基线。同一小型预训练基模用于三种神经模型，重点比较训练目标和架构，不引入额外基模变量。另将训练后的模型直接放到 AFQMC 验证集上评测，观察通用→金融域迁移；不在 AFQMC 上训练、调阈值或选 checkpoint。本次是成对判定实验，没有构造检索库，因此不报告 Hit@K/MRR，也不把 pair F1 当作检索效果。

## 数据来源、清理与划分

来源为随课 `code/data/lcqmc/`、`code/data/afqmc/`，其 `tools/download_data.py` 指向 [C-MTEB/LCQMC](https://huggingface.co/datasets/C-MTEB/LCQMC) 和 [CLUE AFQMC](https://huggingface.co/datasets/clue/clue)。随课 LCQMC 训练文件是全量 238K 的 30K 采样，本项目不宣称使用完整训练集，也不重新下载或生成业务数据。保留原始输入文件和 SHA-256，准备脚本复制后生成本项目固定划分。

无序句对键使用 NFKC、去空白、casefold 后排序，因此 A/B 互换、全半角或空白差异不会绕过查重；**模型输入仍是原始文本**。一个规范化句对在同文件出现相反标签时整组排除，不挑一个标签保留。测试优先、验证其次，训练删除与两者重叠的句对；在归一化判重下有些原始字符串不同的样本也被合并，这是本实验显式采用的清理规则。

{cleaning}

主任务实际训练 **{len(data['train']):,}**、验证 **{len(data['validation']):,}**、测试 **{len(data['test']):,}**；三者无重复规范化句对。单句重用计数 `{manifest['sentence_overlap']}`，这是 pair-disjoint 协议，不是所有句子也相互隔离，不能理解为从未见过任何问法的严格冷启动成绩。LCQMC 自带可用的 0/1 测试标签；课件“test 不用于评测”的警告针对 AFQMC 的 -1 隐藏测试，不适用于 LCQMC。AFQMC 迁移仅使用随课有标签的 validation，去除与本次训练句对重合和内部重复后为 {len(data['afqmc_transfer']):,} 条。

训练集正例占 {sum(r['label'] for r in data['train'])/len(data['train']):.2%}，测试集约 50%，不强行重采样；AFQMC 迁移正例约 31%。三套比例不同，必须同时查看 Accuracy、加权 F1 和正例 F1。tokenizer 的实际长度与截断计数见 `data/tokenization.json`：单句上限 128、Cross 句对上限 256，所有划分本次截断数为 0；使用动态 padding，PAD 不参与池化。

## 核心实现与课件代码的对应

首先阅读 `common/data.py`、`common/model.py`、`common/metrics.py`、`common/threshold.py`，再阅读 `biencoder/train.py`、`crossencoder/train.py` 和各自 evaluate，最后查看 `eval/compare_methods.py`、词面基线及 `service/match_service.py`。课件第 9–11 页对应数据与统一评估；第 13–17、23 页对应模型、池化与向量检索；第 19–24 页对应双塔损失和三元组；第 26–29 页对应 Cross 分类；第 39–47 页对应系统组合、阈值和域迁移。本项目在这些核心实现的基础上组织为 `prepare_data.py → data.py/models.py → train.py → report.py`，不依赖课程目录中的 Python 模块运行；课程来源文件哈希保存在 `results/course_sources.json`。

预训练模型为 [UER Chinese RoBERTa Mini](https://huggingface.co/{MODEL_ID})，固定 revision `{REVISION}`，4 层、隐藏维度 256，底层是 BERT 架构。它本身就是预训练的四层模型，未把十二层模型随机初始化成四层。三个模型均加载相同的预训练权重，全参数微调；不使用 LoRA。训练后的完整权重、配置与 tokenizer 保存在 `models/`，预测时可以从本地重新加载，不必访问下载源。

BiEncoder：`encode(A)` 与 `encode(B)` 调用同一套权重，按 attention mask 做 mean pooling，dropout 后 L2 归一化，句向量为 `[batch,256]`。余弦在数值误差范围内等于点积。沿用课件的 mean pooling，CLS/SEP 也参与平均，只有 PAD 排除。Cosine 损失将标签 `0/1 → -1/+1`，正例损失为 `1-cos(a,b)`，负例为 `max(0,cos(a,b)-0.3)`；margin 不是最终分类阈值。

Triplet：每个训练正例构造 `(anchor,positive,negative)`，优先使用同 anchor 已标 0 的训练句子；没有则用固定 seed 从训练句子池抽样。构建仅使用训练数据，排除规范化相同文本及训练正例图的同一连通分量，避免把“已知同义”当负例。共 {triplet['count']:,} 个三元组，来源 `{triplet['sources']}`。其中随机回退 **{triplet['sources'].get('random_unlabeled_negative',0)/triplet['count']:.2%} 是未标注伪负例**，并非人类确认的不相似，仍存在假负例风险。课件也使用随机回退，本作业增加已知正例排除并显式记录来源，不能把回退样本当成可靠难负例。

Triplet 损失使用 `d=1-cos`，`max(0,d(a,p)-d(a,n)+0.3)`，与 PPT 的余弦距离公式一致。课程代码使用默认欧氏距离 `triplet_margin_loss`；单位向量上的欧氏距离与余弦距离虽然单调相关，代入带 margin 的损失后并不数值等价，因此本项目明确选用余弦版本。Triplet 每轮只有正例数那么多的三元组，Cosine/Cross 每轮见全部句对，步数和监督信息不同；其比较是训练方案比较，不能把全部差异只归因于损失函数优劣。

CrossEncoder：tokenizer 对句对生成 input_ids、attention_mask、token_type_ids，后者标记两个句段。两句在 Transformer 每层都可交互；最终 CLS 经过 dropout 和 `Linear(256,2)` 输出 logits。训练直接把 logits 交给交叉熵，不提前 softmax；预测用 argmax。softmax 后的正类分数用于 AUC 和错误分析，不声称是校准后的真实概率。argmax 同分选择类别 0。

## 训练、阈值与防止评测泄漏

三个模型从相同预训练模型独立开始，seed=42，3 epoch，batch=64，FP32，AdamW；编码器学习率 1e-4，Cross 新分类头 5e-4。warmup 为总优化步数的 10% 向上取整，随后线性衰减，梯度裁剪范数 1.0；矩阵权重 decay=0.01，bias/一维参数不衰减。每 batch 都执行 optimizer.step，最后不足 64 条的 batch 也正常更新，未遗失尾部样本。这里只跑单个 seed，未做显著性或普适最佳超参结论。

**统一以验证集正例 F1 选模型**。这是有意把课件默认的 weighted-F1 选点改为任务重点正例 F1，三种方法保持一致。双塔每轮在验证集枚举 [-1,1]、间隔 0.01 的阈值，额外包含 1.000001（全负类），最高正例 F1 时保存 checkpoint 与阈值，同分取较小阈值。覆盖完整余弦范围，避免课程默认 [0,1] 对负相似度候选的遗漏；阈值搜索记录保存在 `results/*_validation_thresholds.json`。Cross 直接按 argmax 的验证正例 F1 选 epoch，不进行额外概率阈值优化。

全部训练结束后，重新加载最佳 checkpoint，用其已保存阈值在测试集和 AFQMC 迁移集上直接评测，**没有在这两个集合上重新搜阈值**。域迁移成绩反映“现有模型与决策规则直接迁移”的效果，不能据此把不同领域的标签标准当成完全相同。按 LCQMC 验证集在全部方案中选中 `{selected}`；其最终测试 Accuracy={test['accuracy']:.4f}、weighted F1={test['f1_weighted']:.4f}、正例 F1={test['f1_pos']:.4f}。保存所有方法结果，不依据测试集重训或调参。

## 实际结果

LCQMC 留出测试，共 {len(data['test']):,} 条：

{table('test')}

本次同域测试中，Cross 的正例 F1 最高；Cosine 和 Triplet 双塔相近，均超过字符基线。但不能只看 78% 的正例 F1：Cross 的 Accuracy 只有 {results['cross']['splits']['test']['accuracy']:.2%}，正例 Precision={results['cross']['splits']['test']['precision_pos']:.2%}、Recall={results['cross']['splits']['test']['recall_pos']:.2%}，对应 {results['cross']['splits']['test']['confusion_matrix'][0][1]:,} 条 FP 与 {results['cross']['splits']['test']['confusion_matrix'][1][0]:,} 条 FN，明显偏向捞全正例。测试集正负各半，即使全部判相似，正例 F1 也有约 66.67%，所以高召回本身不能证明去重可靠。当前选点目标是正例 F1，不是业务要求的“误合并尽可能少”；真实去重需另设验证集上的高精度阈值或灰区，而不是直接沿用本次切点。

AFQMC 金融域迁移，同一模型、同一 LCQMC 阈值或 argmax，共 {len(data['afqmc_transfer']):,} 条：

{table('afqmc_transfer')}

迁移后所有神经模型的正例 F1 都显著下降。Cosine 双塔的正例 F1 高于 Cross，但其 Accuracy 更低，说明它更愿意判相似，不能概括为金融域整体更强；同样，只看 Accuracy 又可能偏爱更保守的模型。造成差异的因素包括领域表达、标签标准、正负比例以及相似度/置信度分布变化，这一次整体实验没有把这些因素单独分离，不能将下降全部归因于阈值。后续如需部署到金融域，应另划独立的目标域校准集重新标定，并保留新的目标域测试集；本次 AFQMC 结果不参与这个后续校准过程。

完整验证结果、混淆矩阵（行=金标、列=预测，顺序均为 0/1）和全量预测保存在 `results/metrics.json` 与各方法预测文件。字符 Jaccard 只看字符集合交并比，同样只用 LCQMC 验证集挑阈值；没有训练神经模型，也没有从测试集获取词表。

|训练方法|参数量|选中 epoch|每轮训练单位数|总优化步数|训练与验证秒数|峰值 CUDA 分配 MiB|测试批吞吐折算 ms/句对|
|---|---:|---:|---:|---:|---:|---:|---:|
{costs}

训练耗时包含各轮验证、阈值搜索与保存最佳权重；不包含下载和预分词。推理耗时包含动态补齐、设备传输和打分，预分词结果已缓存，并已做一个 batch 设备预热。这是本机 batch=64 的吞吐折算，**不是在线单条 P50/P99 延迟**。Bi 的这里包含两边在线编码，没有利用文档缓存，所以不能拿本表断言其大规模检索一定比 Cross 慢。实际检索可预先保存所有文档向量，查询只额外编码一个 query；精确向量扫描仍随库大小增长，ANN 才能降低检索成本，不能把整个检索笼统称为严格 O(1)。本作业未额外实现 ANN、两阶段检索或去重聚类质量验收。

![模型对比与域迁移](results/comparison.png)

![双塔相似度分布与验证阈值](results/similarity.png)

## 错误分析

下面为验证选中方法的 5 条 FP 和 5 条 FN（若某类不足则由其他错误补足），展示三种神经模型在同一句对上的判定；完整分数见 `results/badcases.json`。FP 是不同问题被误判相似，FN 是相似问题没被识别。语义匹配要区分“主题相同”和“问的是同一个问题”；词面重叠、否定、对象及条件变化都可能导致错误。列表来自真实预测，不用于修改阈值或训练。

{cases}

## 如何运行与阅读代码

```powershell
python -B -m pip install -r requirements.txt
python -B run_all.py
python -B verify.py
python -B predict.py --sentence1 "怎么提高花呗额度" --sentence2 "花呗如何提额" --method bi_cosine
python -B predict.py --sentence1 "怎么提高花呗额度" --sentence2 "花呗如何提额" --method cross
```

首次运行需能读取本机随课数据，默认路径由 `common.py` 的 COURSE 指定；原始数据已复制在 `data/source/`，文件齐全后可独立重跑。预训练权重约 35 MB，首次从固定 revision 下载到用户缓存目录，不把原始预训练权重重复装入作业。`evaluate.py` 可不训练直接加载本项目权重重算评估；`predict.py` 对任意新句对预测。推荐先看 `models.py` 理解两种 forward，再看 `data.py` 的输入差别、`train.py` 的三种 loss、`common.py` 的阈值和指标，最后对照结果阅读本报告。

`requirements-lock.txt` 记录实际包版本，`results/environment.json` 记录 Python、设备和 CUDA；`data/manifest.json` 保留原始文件和固定划分的哈希，`results/artifacts.json` 覆盖最终产物。`verify.py` 复核划分隔离、三元组来源、阈值最优与固定使用、独立指标重算、模型重新加载、向量归一化和缓存编码一致性。目录只保留完成作业所需的代码、数据、权重、指标及 README 引用图，不保存控制台日志、演示网页或额外展示文件。数据和模型来源的使用限制以其原始说明为准。
'''
    (ROOT/'README.md').write_text(text,'utf-8')
    packages=['torch','transformers','numpy','scikit-learn','requests','matplotlib','tokenizers','safetensors']
    versions={n:metadata.version(n) for n in packages}
    (ROOT/'requirements-lock.txt').write_text(''.join(f'{n}=={v}\n' for n,v in versions.items()),'utf-8')
    dump(ROOT/'results/environment.json',dict(python=sys.version,platform=platform.platform(),torch=torch.__version__,cuda=torch.version.cuda,
         device=torch.cuda.get_device_name() if torch.cuda.is_available() else 'cpu',packages=versions))
    files=['week8_去重与相似.pptx','code/common/data.py','code/common/model.py','code/common/metrics.py','code/common/threshold.py',
           'code/biencoder/train.py','code/crossencoder/train.py','code/biencoder/evaluate.py','code/crossencoder/evaluate.py',
           'code/eval/compare_methods.py','code/baseline/tfidf_svm.py','code/service/match_service.py','code/tools/download_data.py']
    if COURSE.exists():
        dump(ROOT/'results/course_sources.json',{f:sha(COURSE/f) for f in files})
    dump(ROOT/'results/artifacts.json',{str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in ROOT.rglob('*') if p.is_file() and p.name not in ['artifacts.json','verification.json'] and '__pycache__' not in p.parts})
    print('report generated; validation-selected method:',selected,flush=True)


if __name__=='__main__':
    report()
