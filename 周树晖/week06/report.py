"""根据真实评估文件生成正文式报告与一张引用图，不填写预期成绩。"""
import json,platform
from importlib.metadata import version
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from common import ROOT,CFG,rows,save
NAMES={'jaccard':'字符 Jaccard','tfidf_lr':'TF-IDF＋逻辑回归','tfidf_svm':'TF-IDF＋线性 SVM','frozen':'冻结 Qwen3 表示＋逻辑回归','lora':'Qwen3＋LoRA＋分类头'}
def report():
    (ROOT/'models/lora_adapter/README.md').write_text('BQ 金融句对分类适配器。基座为固定版本 Qwen/Qwen3-0.6B-Base；需同时加载 models/lora_head.pt，完整配置、指标和复现说明见项目 README.md。\n',encoding='utf-8')
    result=json.loads((ROOT/'results/baselines.json').read_text(encoding='utf-8'))
    for s in ('frozen','lora'):result[s]=json.loads((ROOT/'results'/f'{s}.json').read_text(encoding='utf-8'))
    audit=json.loads((ROOT/'results/data_audit.json').read_text(encoding='utf-8'))
    env={'python':platform.python_version(),**{n:version(n) for n in ('torch','transformers','peft','scikit-learn','numpy','scipy','joblib','matplotlib')}}
    save('results/environment.json',env)
    lines=[f"{n}=={v}" for n,v in env.items() if n!='python']
    (ROOT/'requirements-lock.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    # 完整预测单独落盘，保留每条样本的事实标签与各方法预测。
    out=[]
    for i,r in enumerate(rows('test')):out.append({**r,'predictions':{k:v['predictions'][i] for k,v in result.items()}})
    (ROOT/'results/test_predictions.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in out),encoding='utf-8')
    summary={k:{a:b for a,b in v.items() if a!='predictions'} for k,v in result.items()};save('results/comparison.json',summary)
    plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans'];plt.rcParams['axes.unicode_minus']=False
    fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained');x=np.arange(len(result));w=.35
    axes[0].bar(x-w/2,[v['test']['accuracy'] for v in result.values()],w,label='Accuracy')
    axes[0].bar(x+w/2,[v['test']['macro_f1'] for v in result.values()],w,label='Macro-F1')
    axes[0].set_xticks(x,['Jaccard','TF-IDF LR','TF-IDF SVM','Qwen 冻结','Qwen LoRA'],rotation=15);axes[0].set_ylim(0,1);axes[0].legend();axes[0].set_title('同一独立测试集：800 条 BQ 金融句对')
    cm=np.array(result['lora']['test']['confusion_matrix']);axes[1].imshow(cm,cmap='Blues')
    for (i,j),v in np.ndenumerate(cm):axes[1].text(j,i,str(v),ha='center',va='center')
    axes[1].set(xticks=[0,1],yticks=[0,1],xticklabels=['不同义','同义'],yticklabels=['不同义','同义'],xlabel='预测',ylabel='真实',title='LoRA 分类器混淆矩阵')
    fig.savefig(ROOT/'results/comparison.png',dpi=160);plt.close(fig)
    scores='；'.join(f"{NAMES[k]}的 Accuracy 为 {v['test']['accuracy']:.2%}、Macro-F1 为 {v['test']['macro_f1']:.4f}" for k,v in result.items())
    best=max(result,key=lambda k:result[k]['test']['macro_f1']);hist=json.loads((ROOT/'results/history.json').read_text(encoding='utf-8'))
    text=f'''# 第六周作业：更换数据集与预训练主干的分类对比实验

姓名：周树晖。本周课件《数据接入与分流》的重点，是把一条文本映射到明确的业务标签，再通过置信度和规则决定去向。课程依次介绍规则、TF-IDF 加线性模型、预训练模型分类微调、Prompt 和 LoRA，并强调同一数据、同一评估口径下比较效果与成本。类别不均衡时不能只看 Accuracy，还应看 Macro-F1、每类召回和混淆矩阵；训练和验证中的重复样本会造成泄漏。相关内容见课件第 6—8、16—28、33—40、46—47 页。本作业重点落实规则、传统机器学习、预训练表示和参数高效分类微调的对比，不重复课件的 TNEWS 成绩。

本次将 TNEWS 十五类新闻分类更换为 BQ Corpus 金融问句二分类，判断两个问题是否表达同一意思，0 为不同义、1 为同义；这是句对分类，不是检索排序或生成问答。数据来自课程第八周目录随包提供的 BQ 文件，来源标识为 FinanceMTEB/bq_corpus。先按 NFKC 和空白规范化后的无序句对键全局检查，排除标签冲突，再依次去除训练、验证、测试间重复和句内反序重复。最后固定 seed=42，从既有分区分层抽取训练 2,000、验证 400、测试 800 条，每个集合正负各半，配平分布只用于本次受控对比，不代表线上先验。冲突键数为 {audit['conflicting_pairs_removed']}，各来源 SHA-256、去重数量和最终数据指纹记录在 [data_audit.json](results/data_audit.json)。测试标签不用于选参数或训练轮次。

代码在课程原有思路上做了适配：沿用第六周 common/data.py 的去泄漏原则、tfidf/classify_tfidf.py 的字符 n-gram 与 LinearSVC 路线，以及 bert/train_bert.py 的预训练主干、池化、线性分类头和验证选点流程；LoRA 配置参考 llm_lora/train_lora.py。具体实现为 [prepare_data.py](prepare_data.py)、[baselines.py](baselines.py) 和 [neural.py](neural.py)。字符 Jaccard 在验证集搜索 101 个阈值；TF-IDF 只在训练句子上拟合，使用字符 1—3 gram、两句向量绝对差和逐维乘积作为对称句对特征，对逻辑回归和线性 SVM 各比较 C=0.5、2。预训练主干换为 Qwen/Qwen3-0.6B-Base，固定 revision {CFG['revision']}，两句作为有明确分隔的单条输入，以最后一个有效位置的隐藏向量作句对表示。冻结方案只学习标准化后的线性分类器；LoRA 方案在各层 q/k/v/o 投影添加 r=8、alpha=16、dropout=0.05 的分支，基座冻结，另外训练 1,024→2 的分类头。这里没有生成类别文字，也没有回答段 Loss Mask，是判别式交叉熵分类，不能将结果称为生成式 SFT 的成绩。

LoRA 训练 {CFG['epochs']} 轮，batch=16、最大长度 96，主干适配器学习率 2e-4、分类头 1e-3，AdamW、5% 预热后线性衰减、梯度裁剪 1.0，CUDA 使用 BF16 和非重入梯度检查点。每个 batch 都更新，尾批按实际样本数处理，不存在漏掉梯度累积尾组的问题。按验证 Macro-F1 选择第 {result['lora']['selection']['best_epoch']} 轮，随后重载保存的适配器和分类头再测试。实际 LoRA 参数为 {result['lora']['trainable_backbone_parameters']:,}，分类头为 {result['lora']['trainable_head_parameters']:,}；本次 LoRA 流程记录耗时 {result['lora']['fit_and_evaluation_seconds']:.1f} 秒，PyTorch 峰值分配显存 {result['lora']['peak_allocated_gib']:.2f} GiB。冻结方案的 C 和线性模型 C 均只在验证集选择；其优化算法与神经分类头不同，因此两者是完整方案比较，不能把差距全部归因于 LoRA 一个变量。

在同一批 800 条测试样本上，{scores}。本次测试 Macro-F1 最高的是{NAMES[best]}，这个排名仅描述该固定数据规模、单个随机种子与当前训练预算。结果、每类 precision/recall/F1、混淆矩阵、选点参数和耗时保存在 [comparison.json](results/comparison.json)，逐样本预测保存在 [test_predictions.jsonl](results/test_predictions.jsonl)。图中也给出 LoRA 的错误分布，便于区分把不同问题误判同义与漏掉同义问题。Jaccard 依赖字面重合，TF-IDF 能从监督数据学习特征权重，冻结表示检验通用预训练特征能否直接迁移，LoRA 则让表示向当前任务适配。预训练和参数更多并不保证一定打赢便宜基线，模型选型应同时考虑验证表现、推理成本与错误类型。

![分类对比与混淆矩阵](results/comparison.png)

复现时先安装与本机 GPU 匹配的 PyTorch，再安装 requirements.txt；本机可使用 D:/AI课程/.venvs/sft-week05/Scripts/python.exe。在本目录运行 python -B -X utf8 run_all.py，即依次获取固定版本基座、准备数据、跑基线与两种预训练方案、核验并生成本报告。数据重建默认读取同级课程第八周的 BQ 原始文件，仓库或独立机器也可以直接使用本目录已保存且有指纹的 data 文件，跳过 prepare_data.py，依次执行 baselines.py、neural.py frozen、neural.py lora、verify.py、report.py。基座保存在外部 Hugging Face 缓存，不重复打包；models 中保存线性模型、LoRA 适配器和分类头。新输入可运行 python -B -X utf8 predict.py "信用卡怎么还款" "信用卡如何还款" --method lora，另外四种 method 为 jaccard、tfidf_lr、tfidf_svm、frozen。verify.py 核对去重隔离、数据指纹与五种方法全部测试分数。requirements-lock.txt 与 results/environment.json 记录本次环境。

实验仍有明确边界：这里只使用 BQ 的小规模配平样本，没有评估真实金融流量的类别先验、长期分布变化或多次 seed 的置信区间；最长输入会按 96 token 截断，截断统计见 results/tokenization.json。因果模型的最后位置池化与 BERT 的双向 CLS 并不等同，本次也未宣称超过课件 BERT。规则阈值、模型参数和训练轮次都已在测试前锁定，测试结果不能再用于回头挑配置。后续改进应先查看错误句对中的否定、金额、时间和主体差异，再做对称增强或增加数据；本次没有调用收费 API，也没有将课程包旧成绩当成本次新实验结果。
'''
    (ROOT/'README.md').write_text(text,encoding='utf-8');print('Updated prose report and comparison chart.')
if __name__=='__main__':report()
