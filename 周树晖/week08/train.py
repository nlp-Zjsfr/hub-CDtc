"""三种方法共享划分、基模、选模指标；测试集不参与阈值或 checkpoint 选择。"""
import gc
import json
import math
import time
from functools import partial
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup
from common import ROOT,CONFIG,METHODS,SEED,metrics,threshold_search,seed_all,dump,save_rows,splits
from data import Encodings,build_triplets
from models import Matcher

DEVICE='cuda' if torch.cuda.is_available() else 'cpu'


def move(batch):
    return {k:({n:v.to(DEVICE) for n,v in x.items()} if isinstance(x,dict) else x.to(DEVICE)) for k,x in batch.items()}


@torch.no_grad()
def scores_for(model,rows,cache):
    model.eval()
    loader=DataLoader(rows,batch_size=CONFIG['batch_size'],collate_fn=partial(cache.collate_pairs,method=model.method))
    scores=[]
    logits=[]
    if DEVICE=='cuda':
        torch.cuda.synchronize()
    start=time.perf_counter()
    for batch in loader:
        output=model(move(batch))
        if model.method=='cross':
            logits.extend(output.cpu().tolist())
            scores.extend(output.softmax(-1)[:,1].cpu().tolist())
        else:
            scores.extend(output.cpu().tolist())
    if DEVICE=='cuda':
        torch.cuda.synchronize()
    return np.asarray(scores),logits,time.perf_counter()-start


def evaluate(model,rows,cache,threshold=None,search=False):
    values,logits,elapsed=scores_for(model,rows,cache)
    labels=np.array([r['label'] for r in rows])
    curve=[]
    if model.method=='cross':
        preds=np.asarray(logits).argmax(-1)
    else:
        if search:
            threshold,curve=threshold_search(values,labels)
        assert threshold is not None
        preds=(values>=threshold).astype(int)
    result=dict(metrics(labels,preds,values),threshold=threshold,inference_seconds=elapsed)
    predictions=[dict(id=r['id'],label=int(y),pred=int(p),score=float(s),**({'logits':l} if model.method=='cross' else {}))
                 for r,y,p,s,l in zip(rows,labels,preds,values,logits if logits else [None]*len(rows))]
    return result,predictions,curve


def restore(method):
    ckpt=torch.load(ROOT/'models'/(method+'.pt'),map_location='cpu',weights_only=True)
    model=Matcher(method,pretrained=False).to(DEVICE)
    model.load_state_dict(ckpt['state_dict'])
    return model,ckpt


def train_one(method,data,cache,triples):
    seed_all()
    model=Matcher(method).to(DEVICE)
    rows=triples if method=='bi_triplet' else data['train']
    collate=cache.collate_triplets if method=='bi_triplet' else partial(cache.collate_pairs,method=method)
    loader=DataLoader(rows,batch_size=CONFIG['batch_size'],shuffle=True,generator=torch.Generator().manual_seed(SEED),collate_fn=collate)
    groups={}
    for n,p in model.named_parameters():
        is_head=n.startswith('classifier.')
        decay=p.ndim>1 and 'LayerNorm' not in n
        groups.setdefault((is_head,decay),[]).append(p)
    optimizer=torch.optim.AdamW([dict(params=params,lr=CONFIG['head_lr'] if head else CONFIG['lr'],weight_decay=CONFIG['weight_decay'] if decay else 0.) for (head,decay),params in groups.items()])
    total=len(loader)*CONFIG['epochs']
    scheduler=get_linear_schedule_with_warmup(optimizer,math.ceil(total*CONFIG['warmup_ratio']),total)
    if DEVICE=='cuda':
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    start=time.perf_counter()
    history=[]
    best=-1
    best_epoch=None
    best_threshold=None
    for epoch in range(1,CONFIG['epochs']+1):
        model.train()
        total_loss,total_examples=0.,0
        epoch_start=time.perf_counter()
        for step,batch in enumerate(loader,1):
            batch=move(batch)
            optimizer.zero_grad(set_to_none=True)
            if method=='cross':
                loss=F.cross_entropy(model(batch),batch['labels'])
                size=len(batch['labels'])
            elif method=='bi_cosine':
                u,v=model.encode(batch['a']),model.encode(batch['b'])
                loss=F.cosine_embedding_loss(u,v,batch['labels'].float()*2-1,margin=CONFIG['margin'])
                size=len(batch['labels'])
            else:
                a,p,n=(model.encode(batch[k]) for k in ['a','p','n'])
                # cosine distance 版本，明确区别于课程代码默认的 Euclidean TripletMarginLoss。
                loss=F.relu((1-(a*p).sum(-1))-(1-(a*n).sum(-1))+CONFIG['margin']).mean()
                size=len(a)
            assert torch.isfinite(loss), '训练损失非有限'
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),CONFIG['clip_grad_norm'])
            optimizer.step()
            scheduler.step()
            total_loss+=loss.item()*size
            total_examples+=size
            if step%150==0:
                print(method,'epoch',epoch,'step',step,'/',len(loader),'loss',round(total_loss/total_examples,4),flush=True)
        val,_,curve=evaluate(model,data['validation'],cache,search=method!='cross')
        entry=dict(epoch=epoch,train_loss=total_loss/total_examples,validation=val,seconds=time.perf_counter()-epoch_start)
        history.append(entry)
        print(method,'EPOCH',epoch,'loss',round(entry['train_loss'],4),'val_f1_pos',round(val['f1_pos'],4),'threshold',val['threshold'],flush=True)
        if val['f1_pos']>best:
            best,best_epoch,best_threshold=val['f1_pos'],epoch,val['threshold']
            torch.save(dict(method=method,epoch=epoch,threshold=best_threshold,validation=val,config=CONFIG,
                            state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()}),ROOT/'models'/(method+'.pt'))
            if curve:
                dump(ROOT/'results'/(method+'_validation_thresholds.json'),curve)
        dump(ROOT/'results'/(method+'_training.json'),dict(method=method,history=history,best_epoch=best_epoch,best_f1_pos=best,threshold=best_threshold))
    if DEVICE=='cuda':
        torch.cuda.synchronize()
    report=dict(method=method,history=history,best_epoch=best_epoch,best_f1_pos=best,threshold=best_threshold,
                train_samples_per_epoch=len(rows),optimizer_steps=len(loader)*CONFIG['epochs'],parameters=sum(p.numel() for p in model.parameters()),
                training_and_validation_seconds=time.perf_counter()-start,
                peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2 if DEVICE=='cuda' else None)
    dump(ROOT/'results'/(method+'_training.json'),report)
    del model,optimizer,scheduler
    gc.collect()
    if DEVICE=='cuda':
        torch.cuda.empty_cache()


def jaccard_values(rows):
    result=[]
    for r in rows:
        a,b=set(r['sentence1']),set(r['sentence2'])
        result.append(len(a&b)/max(1,len(a|b)))
    return np.array(result)


def evaluate_all(data,cache):
    results={}
    threshold,curve=threshold_search(jaccard_values(data['validation']),[r['label'] for r in data['validation']])
    dump(ROOT/'results/jaccard_validation_thresholds.json',curve)
    baseline=dict(threshold=threshold,splits={})
    for split in ['validation','test','afqmc_transfer']:
        start=time.perf_counter()
        values=jaccard_values(data[split])
        pred=(values>=threshold).astype(int)
        baseline['splits'][split]=dict(metrics([r['label'] for r in data[split]],pred,values),threshold=threshold,inference_seconds=time.perf_counter()-start)
        save_rows(ROOT/'results'/('jaccard_'+split+'_predictions.jsonl'),[dict(id=r['id'],label=r['label'],pred=int(p),score=float(s)) for r,p,s in zip(data[split],pred,values)])
    results['jaccard']=baseline
    for method in METHODS:
        model,ckpt=restore(method)
        out=dict(threshold=ckpt['threshold'],selected_epoch=ckpt['epoch'],splits={})
        # 一个 batch 设备预热，不改变 eval 模式、权重或阈值。
        scores_for(model,data['validation'][:CONFIG['batch_size']],cache)
        for split in ['validation','test','afqmc_transfer']:
            m,pred,_=evaluate(model,data[split],cache,threshold=ckpt['threshold'])
            out['splits'][split]=m
            save_rows(ROOT/'results'/(method+'_'+split+'_predictions.jsonl'),pred)
        results[method]=out
        del model
    dump(ROOT/'results/metrics.json',results)
    print('FINAL', {k:{s:round(v['f1_pos'],4) for s,v in r['splits'].items()} for k,r in results.items()},flush=True)


def run():
    seed_all()
    data=splits()
    cache=Encodings(data)
    triples,stats=build_triplets(data['train'])
    save_rows(ROOT/'data/triplets.jsonl',triples)
    dump(ROOT/'data/triplet_stats.json',dict(count=len(triples),sources=stats,seed=SEED))
    print('Triplets',len(triples),stats,flush=True)
    for method in METHODS:
        train_one(method,data,cache,triples)
    evaluate_all(data,cache)


if __name__=='__main__':
    run()
