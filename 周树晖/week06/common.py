import hashlib,json,random
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
CFG=json.loads((ROOT/'config.json').read_text(encoding='utf-8'))
def save(path,obj):
    path=ROOT/path;path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def rows(split):
    return [json.loads(x) for x in (ROOT/'data'/f'{split}.jsonl').read_text(encoding='utf-8').splitlines()]
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def metrics(y,p):
    from sklearn.metrics import accuracy_score,f1_score,classification_report,confusion_matrix
    return {'accuracy':float(accuracy_score(y,p)),'macro_f1':float(f1_score(y,p,average='macro',labels=[0,1],zero_division=0)),
            'positive_f1':float(f1_score(y,p,zero_division=0)),
            'per_class':classification_report(y,p,labels=[0,1],output_dict=True,zero_division=0),
            'confusion_matrix':confusion_matrix(y,p,labels=[0,1]).tolist()}
def seed_all():
    random.seed(CFG['seed']);np.random.seed(CFG['seed'])
    import torch
    torch.manual_seed(CFG['seed']);torch.set_num_threads(4)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(CFG['seed'])
