"""公共配置、数据和统一二分类指标。"""
import hashlib
import json
import random
import re
import unicodedata
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix, roc_auc_score

ROOT = Path(__file__).resolve().parent
COURSE = ROOT.parent/'week8-文本匹配/week8-文本匹配'
MODEL_ID = 'uer/chinese_roberta_L-4_H-256'
REVISION = '68d674689f3c9d425e5436149c8acece077187f1'
BASE = Path.home()/'.cache/huggingface/week08-mini'
SEED = 42
METHODS = ['bi_cosine','bi_triplet','cross']
CONFIG = dict(seed=SEED,epochs=3,batch_size=64,max_single=128,max_pair=256,lr=1e-4,head_lr=5e-4,margin=.3,
              warmup_ratio=.1,weight_decay=.01,clip_grad_norm=1.,dropout=.1,selection='validation_f1_pos',precision='float32')


def load(path):
    return [json.loads(line) for line in Path(path).read_text('utf-8').splitlines() if line.strip()]


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8')


def save_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),'utf-8')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def normalized(text):
    return re.sub(r'\s+','',unicodedata.normalize('NFKC',text)).casefold()


def pair_key(row):
    return tuple(sorted((normalized(row['sentence1']),normalized(row['sentence2']))))


def seed_all():
    import torch
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False


def metrics(labels, preds, scores=None):
    out = dict(n=len(labels),accuracy=float(accuracy_score(labels,preds)),
               f1_weighted=float(f1_score(labels,preds,average='weighted',zero_division=0)),
               f1_pos=float(f1_score(labels,preds,average='binary',pos_label=1,zero_division=0)),
               precision_pos=float(precision_score(labels,preds,zero_division=0)),
               recall_pos=float(recall_score(labels,preds,zero_division=0)),
               confusion_matrix=confusion_matrix(labels,preds,labels=[0,1]).tolist())
    if scores is not None:
        out['roc_auc']=float(roc_auc_score(labels,scores)) if len(set(labels))==2 else None
    return out


def threshold_search(scores, labels):
    # 完整余弦范围，另加大于 1 的候选，覆盖“全部预测负例”。同分取较小阈值。
    grid=np.append(np.linspace(-1,1,201),1.000001)
    records=[]
    for t in grid:
        m=metrics(labels,(np.asarray(scores)>=t).astype(int))
        records.append(dict(threshold=float(t),f1_pos=m['f1_pos'],f1_weighted=m['f1_weighted'],accuracy=m['accuracy']))
    best=max(records,key=lambda r:r['f1_pos'])
    return best['threshold'],records


def splits():
    return {s:load(ROOT/'data'/(s+'.jsonl')) for s in ['train','validation','test','afqmc_transfer']}
