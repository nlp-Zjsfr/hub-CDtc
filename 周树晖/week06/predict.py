"""加载训练产物对一对新的金融问句分类；输出 1=同义，0=不同义。"""
import argparse,json,joblib,torch
from torch import nn
from peft import PeftModel
from common import ROOT
from neural import tokenizer,encode,backbone,pooled,context
from baselines import features,jaccard
def main():
    torch.set_num_threads(4)
    p=argparse.ArgumentParser();p.add_argument('a');p.add_argument('b');p.add_argument('--method',default='tfidf_svm',choices=['jaccard','tfidf_lr','tfidf_svm','frozen','lora']);a=p.parse_args()
    rs=[{'sentence1':a.a,'sentence2':a.b}]
    if a.method=='jaccard':
        t=json.loads((ROOT/'results/baselines.json').read_text(encoding='utf-8'))['jaccard']['selection']['threshold'];pred=int(jaccard(rs[0])>=t)
    elif a.method.startswith('tfidf'):
        artifact=joblib.load(ROOT/'models'/f'{a.method}.joblib');pred=int(artifact['classifier'].predict(features(artifact['vectorizer'],rs))[0])
    else:
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');base=backbone(device);tok=tokenizer()
        if a.method=='lora':base=PeftModel.from_pretrained(base,ROOT/'models/lora_adapter')
        base.eval();b={k:v.to(device) for k,v in encode(tok,rs).items()}
        with torch.no_grad(),context(device):z=pooled(base,b)
        if a.method=='frozen':pred=int(joblib.load(ROOT/'models/frozen_head.joblib').predict(z.cpu().numpy())[0])
        else:
            h=nn.Linear(z.shape[-1],2).to(device);h.load_state_dict(torch.load(ROOT/'models/lora_head.pt',map_location=device,weights_only=True))
            with torch.no_grad(),context(device):pred=int(h(z).argmax(-1))
    print(json.dumps({'label':pred,'meaning':'同义' if pred else '不同义','method':a.method},ensure_ascii=False))
if __name__=='__main__':main()
