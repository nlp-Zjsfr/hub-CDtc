"""从本次实际训练结果生成报告、图表和错误案例。"""
import json
from collections import Counter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import ROOT, TYPES, MODEL_ID, REVISION, dump, load, splits, sha

NAMES = {'dictionary':'词典最长匹配','lstm_linear':'BiLSTM + Linear','lstm_crf':'BiLSTM + CRF','tiny_linear':'Tiny-RoBERTa + Linear','tiny_crf':'Tiny-RoBERTa + CRF'}


def pretty(name):
    return NAMES[name.removesuffix('_hard')] + (' + 硬约束' if name.endswith('_hard') else '')


def report():
    metrics = json.loads((ROOT/'results/metrics.json').read_text('utf-8'))
    manifest = json.loads((ROOT/'data/manifest.json').read_text('utf-8'))
    selected = max(metrics,key=lambda k:metrics[k]['val_f1'])
    dump(ROOT/'results/selection.json',dict(method=selected,criterion='最高验证集严格实体级 micro-F1；同分按预定义方法顺序',val_f1=metrics[selected]['val_f1']))
    data = splits()
    predictions = load(ROOT/'results'/(selected+'_predictions.jsonl'))
    categories = Counter()
    cases = []
    for row,pred in zip(data['test'],predictions,strict=True):
        gold, guessed = set(map(tuple,row['entities'])), set(map(tuple,pred['entities']))
        missing,extra = gold-guessed,guessed-gold
        if not missing and not extra:
            continue
        flags = set()
        for a,b,t in missing:
            if any(a==c and b==d and t!=u for c,d,u in extra):
                flags.add('类型混淆')
            elif any(t==u and max(a,c)<min(b,d) for c,d,u in extra):
                flags.add('边界错误')
            else:
                flags.add('漏抽')
        for a,b,t in extra:
            if not any(max(a,c)<min(b,d) for c,d,u in missing):
                flags.add('多抽')
        categories.update(flags)
        cases.append(dict(id=row['id'],text=row['text'],gold=row['entities'],pred=pred['entities'],categories=sorted(flags)))
    # 每类至少展示代表性错误，其余按测试文件顺序补足 10 条。
    chosen = []
    for category in ['边界错误','类型混淆','漏抽','多抽']:
        case = next((x for x in cases if category in x['categories'] and x not in chosen),None)
        if case:
            chosen.append(case)
    chosen += [x for x in cases if x not in chosen][:10-len(chosen)]
    dump(ROOT/'results/badcases.json',dict(method=selected,count_unit='含该错误的句子数；同一句可属于多类',counts=dict(categories),examples=chosen))
    fig,axes = plt.subplots(1,3,figsize=(18,5))
    names = list(metrics)
    axes[0].barh(names,[metrics[n]['f1'] for n in names],color=['#3d87b8' if not n.endswith('_hard') else '#389d71' for n in names])
    axes[0].set(xlim=(0,1),title='Held-out strict entity micro-F1')
    for name,m in metrics.items():
        if 'training' in m and not name.endswith('_hard'):
            h=m['training']['history']
            axes[1].plot([x['epoch'] for x in h],[x['val_f1'] for x in h],marker='.',label=name)
    axes[1].set(xlabel='Epoch',ylabel='Validation entity F1',title='Validation curves')
    axes[1].legend()
    axes[2].barh(TYPES,[metrics[selected]['per_type'][t]['f1'] for t in TYPES],color='#389d71')
    axes[2].set(xlim=(0,1),title=f'Per-type F1: {selected}')
    fig.tight_layout()
    fig.savefig(ROOT/'results/comparison.png',dpi=160)
    plt.close(fig)
    header = '|方法|验证 F1|测试 Precision|测试 Recall|测试 F1|整句完全正确率|非法 BIO 处数|批处理毫秒/句|\n|---|---:|---:|---:|---:|---:|---:|---:|'
    table = '\n'.join('|'+pretty(n)+'|'+ '|'.join(f'{metrics[n][k]:.4f}' for k in ['val_f1','precision','recall','f1','sentence_exact'])+f"|{metrics[n].get('illegal_positions','不适用')}|{1000*metrics[n]['inference_seconds']/metrics[n]['n']:.2f}|" for n in names)
    costs = '\n'.join(f"|{pretty(n)}|{m['training']['parameters']:,}|{m['training']['best_epoch']}|{m['training']['training_and_validation_seconds']:.1f}|{m['training']['peak_allocated_mib']:.1f}|" for n,m in metrics.items() if 'training' in m and not n.endswith('_hard'))
    per_type = '\n'.join(f"|{t}|{metrics[selected]['per_type'][t]['gold']}|{metrics[selected]['per_type'][t]['precision']:.4f}|{metrics[selected]['per_type'][t]['recall']:.4f}|{metrics[selected]['per_type'][t]['f1']:.4f}|" for t in TYPES)
    examples = []
    for i,c in enumerate(chosen,1):
        def render(spans):
            return '；'.join(f'`{c["text"][a:b]}`（{t}, [{a},{b})）' for a,b,t in spans) or '空'
        examples.append(f"{i}. {c['id']}｜{'、'.join(c['categories'])}。原文：{c['text']}\n\n   金标：{render(c['gold'])}。预测：{render(c['pred'])}。")
    deltas = '\n\n'.join(f"{pretty(n)} 添加硬约束后，F1 从 {metrics[n]['f1']:.4f} 变为 {metrics[n+'_hard']['f1']:.4f}，变化 {(metrics[n+'_hard']['f1']-metrics[n]['f1'])*100:+.2f} 个百分点；非法 BIO 从 {metrics[n]['illegal_positions']} 处变为 {metrics[n+'_hard']['illegal_positions']} 处。两行使用相同权重，只有解码变化。" for n in ['lstm_linear','lstm_crf','tiny_linear','tiny_crf'])
    text = f'''# 第七周作业：更换数据集后的中文实体抽取方法对比

作者：周树晖。完成日期：2026-12-06。本项目在本地完成训练与评测。

## 本周内容与作业目标

本周 PPT《week7_信息抽取》从金融公告的事件类型、触发词和论元入手，讲解规则、BiLSTM-CRF、BERT 序列标注、两段式 pipeline，以及大模型 zero/few-shot 和 LoRA 生成 JSON。与第六周的整句分类不同，抽取不仅要知道“是什么”，还要给出“在哪里”：边界、类别和位置必须共同正确。BIO 把抽取转成逐字符预测；CRF 学习标签间的转移关系，Viterbi 寻找全局最优路径，硬约束进一步禁止非法 I 标签。生成式方法则要额外检查 JSON 结构、类型白名单和实体是否确实出现在原文。

作业选择“更换数据集和预训练模型”这一方向，把课件主实验的 DuEE-Fin 金融事件抽取换成 CLUENER2020 十类中文命名实体抽取，预训练编码器换成 2 层、128 隐藏维度的 UER Tiny-RoBERTa。实现词典、BiLSTM、Tiny-RoBERTa 三条路线，分别比较 Linear、CRF 和同权重硬约束，共 9 组结果。这里比较的是实体抽取，不包含事件角色绑定、多事件组装或生成式 API；不把不同任务、不同样本量的课件数字混进本次排名。

## 数据与可复现边界

数据来自 [CLUENER2020 官方项目](https://github.com/CLUEbenchmark/CLUENER2020)及其下载脚本指向的 [公开压缩包]({manifest['source_url']})。官方训练 10,748 条、开发 1,343 条；原始标签的右端点是闭区间，本项目统一改成左闭右开。实体类型为 address/book/company/game/government/movie/name/organization/position/scene，展开成 21 个 BIO 标签。实体文本逐条核对原文，不对文本做归一化或删除空白；只用删除空白后的文本键查重，避免相同输入跨集合泄漏。

过滤统计为 `{manifest['removed_duplicates']}`：训练集中 1 条存在不同实体重叠，单层 BIO 无法完整表达，因此整条排除，绝不覆盖金标后继续当完整标注评测。去重后 seed=42 打乱，先取 500 条验证，再取 4,000 条训练；官方开发集 1,343 条作为本作业的最终留出测试。它不是官方隐藏测试成绩，也不是全量训练榜单成绩。未被选中的官方训练样本不参与词典、词表或训练。各集合最长 50 字，本次没有截断。原始文件、切分文件、类型分布及 SHA-256 见 `data/manifest.json`。

## 数据流与模型设计

`prepare_data.py → common.py → models.py/crf.py → train.py → report.py` 是主要依赖顺序。数据准备负责位置转换和无重叠检查；公共模块负责 BIO 与实体的双向转换、统一计分；模型模块负责字符编码、线性头和约束；训练脚本负责验证选模并最终统一测试。`predict.py` 加载保存权重抽取新文本，`verify.py` 负责独立复核和重新加载复现。

词典只从训练实体收集“表面文本→多数类型”，类型同票按字母序，推理从左到右最长匹配；没有预训练或梯度更新，但使用了标注信息，因此不能称作无监督或零样本。BiLSTM 的字符词表也只来自训练集，字符嵌入 128 维，双向 LSTM 每方向 128 维，使用 packed sequence，避免右侧 PAD 干扰反向状态，接 dropout=0.2 和 21 维线性头。Linear 用逐字交叉熵，PAD=-100；CRF 用整条序列的负对数似然，PAD 通过连续有效位置 mask 排除。

Tiny-RoBERTa 来自 [UER 模型页](https://huggingface.co/{MODEL_ID})，固定 revision `{REVISION}`，加载已有预训练权重并全参数微调，绝非随机初始化的两层 BERT。每个字符单独分词并保存首子词位置，编码器输出通过 gather 还原为字符向量；一个字符有多个子词时只监督首子词，空白不产生 token 时用 UNK 保留原始字符位置，CLS/SEP 和 PAD 都不进入字符损失。编码器仍可看到所有子词。保存了 tokenizer、模型配置及下载权重哈希，权重缓存放在用户缓存目录；训练后的模型可直接用本项目内的配置和 checkpoint 重新加载。

CRF 来自本周 `code/common/crf.py` 的 CRF 类，保留前向算法、路径分数和 Viterbi 主逻辑，未引入第三方 CRF 包。约束解码要求开头只能是 O 或 B-X，I-X 的前驱只能是 B-X 或 I-X。Linear 的约束 Viterbi 使用零转移分，CRF 的约束 Viterbi 使用已学习转移分；二者都把非法分数置 -10000。本实验分数范围内验证非法数为零，但有限负数不等价于数学上的负无穷。软 CRF 训练允许所有转移，硬约束只用于推理；不能把“学了 CRF”直接理解为“保证 BIO 合法”。

## 训练方法与评估口径

四个神经模型均训练 8 epoch、batch=32、seed=42，AdamW、warmup=10%、线性衰减、梯度范数裁剪 1.0。BiLSTM 学习率 0.001；Tiny 编码器 0.0003，新头和 CRF 0.0015。Tiny 比课件的 BERT-base 小很多，因此使用更积极的微调学习率，这是本次事先固定的配置，并非通用最佳值。矩阵权重 decay=0.01，bias/一维参数不衰减。全程 FP32；所有方法均使用同一训练、验证、测试集合。不同架构的学习率按模型特点设定，所以跨架构结果代表本配置的方案对比；相同编码器下 Linear/CRF、同权重软/硬解码才是控制更严格的消融。单随机种子没有提供显著性结论。

每个 epoch 只看验证集“默认解码”的严格实体 micro-F1 保存最佳 checkpoint；硬约束复用该 checkpoint，避免同时更换选模点和解码器。全部训练结束后才测最终留出集。方法选择以这些固定 checkpoint 的验证 F1 为准：选中 **{pretty(selected)}**，验证 F1={metrics[selected]['val_f1']:.4f}，其测试 F1={metrics[selected]['f1']:.4f}；报告所有方案的结果，不依据测试集重新调参。硬约束的验证分数是同 checkpoint 的事后消融，不声称为其逐 epoch 单独调优后的上限。

核心指标是实体集合中 `(start,end,type)` 三项同时一致才算 TP，micro Precision=TP/预测实体数，Recall=TP/金标实体数，F1 为其调和平均。另报每类型指标、整句实体集合完全正确率和字符级非法 BIO 数。非法 I 在统一评估中按新实体起点容错解码，但非法数另外保留，所有方法口径相同。没有用大量 O 标签托高的 token accuracy 来代替抽取质量。

## 本次实际结果

{header}
{table}

词典没有 BIO 标签序列，因此非法数不适用。整句正确率要求该句全部实体无漏抽、多抽、类型错或边界错。

{deltas}

|训练模型|参数量|验证选中 epoch|训练及验证秒数|CUDA 峰值分配 MiB|
|---|---:|---:|---:|---:|
{costs}

时间来自本机 GPU，训练耗时包含每轮验证、checkpoint 保存；推理是 batch=32 的全测试集吞吐折算毫秒/句，包含 CPU 数据整理与解码，预先缓存分词并做设备预热，不等于在线单条延迟。词典为 CPU；神经模型为 GPU，不作纯硬件性能结论。峰值为 `torch.cuda.max_memory_allocated`，不是 nvidia-smi 的总显存。硬约束不增加训练轮次，但增加解码开销；结果图和 JSON 都由本次实际运行生成。

![抽取效果与训练曲线](results/comparison.png)

|类型|测试金标实体|Precision|Recall|F1（验证选中方法）|
|---|---:|---:|---:|---:|
{per_type}

## 错误分析与能力边界

所选方法的错误句子按边界、类型混淆、漏抽、多抽分类，计数为 `{dict(categories)}`。同一句可属于多类，不能把这些数相加解释成总错误句数。边界错只统计同类型且区间重叠的未匹配实体；类型错要求边界相同；其余归漏抽或多抽，因此这是可复现的简化归因，并非人工逐条最终裁定。下面展示十条真实预测，完整位置和类别见 `results/badcases.json`。

{chr(10).join(examples)}

这些错误提醒我们：合法 BIO 只保证标签序列结构，不保证实体语义正确。词典对未见名称和上下文歧义无能为力；BiLSTM 能学习上下文但依赖当前小样本；Tiny 迁移了预训练知识，却仅两层，不能代替完整 BERT-base 或大模型的能力结论。下一步可固定本数据划分增加模型规模、重复随机种子，或另设生成式抽取实验，并额外报告 JSON 合法率、原文可对齐率和调用成本。本次不提供未运行 API 的推测成绩。

## 与课件核心代码的对应

课件第 5–9 页的数据结构，对应 `common/event_data.py` 的读取、span/BIO 转换和 dataset；本作业改为 CLUENER 实体结构，保留 offsets 与严格还原检查。第 10–23 页序列标注、对齐和 CRF，对应 `bilstm_crf/train.py`、`bert/train.py`、`common/models.py`、`common/crf.py`、`bert/evaluate_hard_constraint.py`；本作业保留其共享编码器接口、分层学习率、验证选模、Viterbi 与 BIO 约束，并补充 packed LSTM 与空白字符位置处理。词典路线参考 `rule/run_rule.py` 的训练集构词典与长匹配思想。第 24 页 `bert_pipeline/train.py` 是事件检测/类型/角色专家链路，因本作业是实体抽取不直接搬用。第 27–36 页对应 `llm_zero_shot/event_prompt.py`、`llm_extract.py` 和 `llm_lora/train_sft.py`：schema prompt、原文对齐、只监督答案的 SFT 及输出校验已阅读，本次选择判别式比较，不调用外部 API。第 40–43 页统一评估和 badcase，对应 `common/eval_utils.py`、`evaluate_events.py`，本作业换成实体级评估并保存全部预测。课程数字只用于理解方法，不作为本作业结果。

## 运行与文件

在本目录安装 `requirements.txt` 后执行：

```powershell
python -B run_all.py
python -B verify.py
python -B predict.py --text "北京勘察设计协会副会长兼秘书长周荫如" --method selected
```

`run_all.py` 包含下载、切分、四个模型训练、九组评估和报告更新。训练需要下载约 13 MB 预训练权重，默认使用 CUDA，可在 CPU 运行但较慢。预测只加载本地 checkpoint、模型配置和 tokenizer，不下载预训练模型。`requirements-lock.txt` 记录实际包版本；`results/environment.json` 记录设备。`models/` 保存四个最佳权重、训练字表、词典、Tiny 配置和 tokenizer；`data/` 保存来源与固定切分；`results/` 仅保留指标、训练曲线数据、全量预测、错误案例与 README 引用的图，不放演示页面或无关过程日志。项目数据及模型仅作课程学习用途，使用限制以原数据和模型来源说明为准。
'''
    (ROOT/'README.md').write_text(text,'utf-8')
    dump(ROOT/'results/artifacts.json',{str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in ROOT.rglob('*') if p.is_file() and p.name not in ['artifacts.json','verification.json'] and '__pycache__' not in p.parts})
    print('README generated; selected:',selected,flush=True)


if __name__ == '__main__':
    report()
