"""复用第六周的预训练主干+池化+分类头思路，换为 Qwen3 并加入 LoRA 对照。
本文件做判别式句对分类，不使用生成式 SFT；损失是每个句对的二分类交叉熵。
"""
import argparse,math,time
from contextlib import nullcontext
import numpy as np
import torch
from torch import nn
from transformers import AutoTokenizer,AutoModel
from peft import LoraConfig,get_peft_model,PeftModel
from common import ROOT,CFG,rows,save,metrics,seed_all
def tokenizer():
    t=AutoTokenizer.from_pretrained(CFG['model_id'],revision=CFG['revision'],local_files_only=True);t.pad_token=t.eos_token;return t
def encode(tok,rs):
    texts=[f"问题一：{r['sentence1']}\n问题二：{r['sentence2']}" for r in rs]
    return tok(texts,padding=True,truncation=True,max_length=CFG['max_length'],return_tensors='pt')
def backbone(device):
    return AutoModel.from_pretrained(CFG['model_id'],revision=CFG['revision'],local_files_only=True,dtype=torch.bfloat16 if device.type=='cuda' else torch.float32).to(device)
def context(device):return torch.autocast('cuda',dtype=torch.bfloat16) if device.type=='cuda' else nullcontext()
def pooled(model,b):
    hs=model(**b,return_dict=True,use_cache=False).last_hidden_state
    idx=b['attention_mask'].sum(1)-1
    return hs[torch.arange(hs.size(0),device=hs.device),idx].float()
def batches(enc,y,shuffle=False):
    indices=torch.randperm(len(y)) if shuffle else torch.arange(len(y))
    for ids in indices.split(CFG['batch_size']):yield {k:v[ids] for k,v in enc.items()},y[ids]
@torch.no_grad()
def evaluate(base,head,enc,y,device):
    base.eval();head.eval();ps=[]
    for b,_ in batches(enc,y):
        with context(device):z=pooled(base,{k:v.to(device) for k,v in b.items()});logits=head(z)
        ps+=logits.argmax(-1).cpu().tolist()
    return metrics(y.tolist(),ps),ps
def run(mode):
    seed_all();device=torch.device('cuda' if torch.cuda.is_available() else 'cpu');tok=tokenizer()
    rs={s:rows(s) for s in ('train','val','test')};enc={s:encode(tok,v) for s,v in rs.items()};ys={s:torch.tensor([r['label'] for r in v]) for s,v in rs.items()}
    base=backbone(device);head=nn.Linear(base.config.hidden_size,2).to(device);start=time.perf_counter()
    if mode=='frozen':
        from sklearn.linear_model import LogisticRegression
        base.requires_grad_(False);base.eval();feats={}
        with torch.no_grad():
            for s in rs:
                zs=[]
                for b,_ in batches(enc[s],ys[s]):
                    with context(device):z=pooled(base,{k:v.to(device) for k,v in b.items()})
                    zs.append(z.cpu().numpy())
                feats[s]=np.concatenate(zs)
        best=None
        for C in (.05,.5,5.):
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
            m=make_pipeline(StandardScaler(),LogisticRegression(C=C,max_iter=2000,random_state=42)).fit(feats['train'],ys['train'].numpy())
            f=metrics(ys['val'].tolist(),m.predict(feats['val']))['macro_f1']
            if best is None or f>best[0]:best=(f,C,m)
        import joblib
        (ROOT/'models').mkdir(exist_ok=True);joblib.dump(best[2],ROOT/'models/frozen_head.joblib')
        ps=best[2].predict(feats['test']).tolist();result={'selection':{'C':best[1],'val_macro_f1':best[0]},'test':metrics(ys['test'].tolist(),ps),'predictions':ps,'trainable_backbone_parameters':0}
    else:
        base=get_peft_model(base,LoraConfig(r=CFG['lora_r'],lora_alpha=CFG['lora_alpha'],target_modules=['q_proj','k_proj','v_proj','o_proj'],lora_dropout=.05,bias='none'))
        base.config.use_cache=False;base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False});base.enable_input_require_grads()
        params=[p for p in base.parameters() if p.requires_grad];optimizer=torch.optim.AdamW([{'params':params,'lr':CFG['learning_rate']},{'params':head.parameters(),'lr':CFG['head_learning_rate']}],weight_decay=.01)
        total=math.ceil(len(ys['train'])/CFG['batch_size'])*CFG['epochs'];step=0;best=-1;history=[]
        for epoch in range(1,CFG['epochs']+1):
            base.train();head.train();loss_sum=0.
            for b,y in batches(enc['train'],ys['train'],True):
                step+=1;warm=max(1,int(total*.05));factor=step/warm if step<=warm else max(.1,(total-step)/max(1,total-warm))
                for g,lr in zip(optimizer.param_groups,[CFG['learning_rate'],CFG['head_learning_rate']]):g['lr']=lr*factor
                optimizer.zero_grad(set_to_none=True)
                with context(device):logits=head(pooled(base,{k:v.to(device) for k,v in b.items()}));loss=nn.functional.cross_entropy(logits.float(),y.to(device))
                if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
                loss.backward();torch.nn.utils.clip_grad_norm_(params+list(head.parameters()),1.);optimizer.step();loss_sum+=loss.item()*len(y)
            val,_=evaluate(base,head,enc['val'],ys['val'],device);history.append({'epoch':epoch,'train_loss':loss_sum/len(ys['train']),'val':val})
            print('epoch',epoch,'val',val['macro_f1'],flush=True)
            if val['macro_f1']>best:
                best=val['macro_f1'];base.save_pretrained(ROOT/'models/lora_adapter');torch.save(head.state_dict(),ROOT/'models/lora_head.pt');best_epoch=epoch
        save('results/history.json',history)
        del base;torch.cuda.empty_cache()
        base=PeftModel.from_pretrained(backbone(device),ROOT/'models/lora_adapter');head.load_state_dict(torch.load(ROOT/'models/lora_head.pt',map_location=device,weights_only=True))
        m,ps=evaluate(base,head,enc['test'],ys['test'],device)
        result={'selection':{'best_epoch':best_epoch,'val_macro_f1':best},'test':m,'predictions':ps,'trainable_backbone_parameters':sum(p.numel() for p in params),'trainable_head_parameters':sum(p.numel() for p in head.parameters())}
    result.update({'fit_and_evaluation_seconds':time.perf_counter()-start,'device':str(device),'peak_allocated_gib':torch.cuda.max_memory_allocated()/1024**3 if device.type=='cuda' else None})
    save(f'results/{mode}.json',result);print(mode,result['test']['macro_f1'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['frozen','lora']);run(p.parse_args().mode)
