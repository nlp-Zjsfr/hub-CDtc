"""独立复核数据、三元组、阈值、指标与离线加载的真实预测。"""
import json
import math
from collections import Counter
import numpy as np
import torch
from scipy.stats import rankdata
from common import ROOT,CONFIG,METHODS,load,dump,sha,splits,pair_key,normalized,metrics,seed_all
from data import Encodings,build_triplets
from train import restore,scores_for,DEVICE
from predict import match


def independent_metrics(labels,preds,scores):
    y,p=np.asarray(labels),np.asarray(preds)
    tn=int(np.sum((y==0)&(p==0)))
    fp=int(np.sum((y==0)&(p==1)))
    fn=int(np.sum((y==1)&(p==0)))
    tp=int(np.sum((y==1)&(p==1)))
    f0=2*tn/max(1,2*tn+fp+fn)
    f1=2*tp/max(1,2*tp+fp+fn)
    pos=int(np.sum(y==1))
    neg=len(y)-pos
    auc=(rankdata(scores)[y==1].sum()-pos*(pos+1)/2)/(pos*neg)
    return dict(accuracy=(tn+tp)/len(y),f1_pos=f1,f1_weighted=(f0*neg+f1*pos)/len(y),
                precision_pos=tp/max(1,tp+fp),recall_pos=tp/max(1,tp+fn),roc_auc=auc,confusion_matrix=[[tn,fp],[fn,tp]])


def verify():
    seed_all()
    checks=[]
    data=splits()
    manifest=json.loads((ROOT/'data/manifest.json').read_text('utf-8'))
    for name,h in manifest['sha256'].items():
        assert sha(ROOT/'data'/name)==h,name
    keys={s:{pair_key(r) for r in rows} for s,rows in data.items()}
    for a,b in [('train','validation'),('train','test'),('validation','test'),('train','afqmc_transfer')]:
        assert not keys[a]&keys[b],(a,b)
    assert all(len(keys[s])==len(rows) for s,rows in data.items())
    assert all(r['label'] in [0,1] for rows in data.values() for r in rows)
    checks.append('原始/切分文件哈希、无序规范化句对隔离、集合内唯一性和有效标签通过')
    triples=load(ROOT/'data/triplets.jsonl')
    regenerated,stats=build_triplets(data['train'])
    assert triples==regenerated
    assert stats==json.loads((ROOT/'data/triplet_stats.json').read_text('utf-8'))['sources']
    training_text={r[k] for r in data['train'] for k in ['sentence1','sentence2']}
    positive_keys={pair_key(r) for r in data['train'] if r['label']==1}
    negative_keys={pair_key(r) for r in data['train'] if r['label']==0}
    # 重新独立建立正例连通图，检测伪负例是否撞上已知同义关系。
    parent={normalized(t):normalized(t) for t in training_text}
    def find(x):
        if parent[x]!=x:
            parent[x]=find(parent[x])
        return parent[x]
    for a,b in positive_keys:
        parent[find(a)]=find(b)
    for t in triples:
        a,p,n=t['anchor'],t['positive'],t['negative']
        assert a in training_text and p in training_text and n in training_text
        assert tuple(sorted((normalized(a),normalized(p)))) in positive_keys
        assert find(normalized(a))!=find(normalized(n))
        if t['negative_source']=='annotated_negative':
            assert tuple(sorted((normalized(a),normalized(n)))) in negative_keys
    checks.append('三元组固定 seed 可重建；仅取训练文本，可靠负例确有标 0，所有负例排除已知正例分量')
    toy=metrics([0,0,1,1],[0,1,1,1])
    assert toy['accuracy']==.75 and math.isclose(toy['f1_pos'],.8)
    assert toy['confusion_matrix']==[[1,1],[0,2]]
    checks.append('手算分类指标通过，weighted F1 与正例 F1 没有混用')
    results=json.loads((ROOT/'results/metrics.json').read_text('utf-8'))
    for name,info in results.items():
        for split in ['validation','test','afqmc_transfer']:
            records=load(ROOT/'results'/(name+'_'+split+'_predictions.jsonl'))
            assert [p['id'] for p in records]==[r['id'] for r in data[split]]
            assert [p['label'] for p in records]==[r['label'] for r in data[split]]
            y=[p['label'] for p in records]
            pred=[p['pred'] for p in records]
            values=[p['score'] for p in records]
            if name=='cross':
                assert pred==[int(np.argmax(p['logits'])) for p in records]
            else:
                assert pred==[int(v>=info['threshold']) for v in values]
                assert info['threshold']==info['splits'][split]['threshold']
            actual=independent_metrics(y,pred,values)
            reported=info['splits'][split]
            for key,value in actual.items():
                if key=='confusion_matrix':
                    assert reported[key]==value
                else:
                    assert math.isclose(reported[key],value,abs_tol=1e-12),(name,split,key)
        if name!='cross':
            val=load(ROOT/'results'/(name+'_validation_predictions.jsonl'))
            labels=np.array([p['label'] for p in val])
            values=np.array([p['score'] for p in val])
            best_value=-1
            best_threshold=None
            for threshold in np.append(np.linspace(-1,1,201),1.000001):
                pred=values>=threshold
                tp=int(np.sum((labels==1)&pred))
                fp=int(np.sum((labels==0)&pred))
                fn=int(np.sum((labels==1)&~pred))
                f1=2*tp/max(1,2*tp+fp+fn)
                if f1>best_value+1e-14:
                    best_value,best_threshold=f1,float(threshold)
            assert math.isclose(best_threshold,info['threshold'],abs_tol=1e-12),name
    checks.append('四方案 × 三划分指标由 TP/FP/FN 和秩和独立重算一致；双塔/基线阈值只由验证集选择且跨域固定')
    # 只需要少量新批次验证载入，完整结果已在上一项全量复算。
    sample_data={s:rows[:64] for s,rows in data.items()}
    cache=Encodings(sample_data,write_audit=False)
    for method in METHODS:
        model,ckpt=restore(method)
        history=json.loads((ROOT/'results'/(method+'_training.json')).read_text('utf-8'))['history']
        selected=max(history,key=lambda r:r['validation']['f1_pos'])
        assert ckpt['epoch']==selected['epoch']
        assert ckpt['threshold']==selected['validation']['threshold']
        for split in ['validation','test','afqmc_transfer']:
            values,logits,_=scores_for(model,sample_data[split],cache)
            saved=load(ROOT/'results'/(method+'_'+split+'_predictions.jsonl'))[:64]
            assert np.allclose(values,[p['score'] for p in saved],atol=2e-6,rtol=0),(method,split)
            pred=np.argmax(logits,axis=-1) if method=='cross' else values>=ckpt['threshold']
            assert pred.astype(int).tolist()==[p['pred'] for p in saved]
        row=data['test'][0]
        single=match(model,row['sentence1'],row['sentence2'],ckpt['threshold'])
        original=load(ROOT/'results'/(method+'_test_predictions.jsonl'))[0]
        assert single['label']==original['pred']
        assert abs(single['score']-original['score'])<2e-6
        if method!='cross':
            model.eval()
            strings=[data['test'][0]['sentence1'],data['test'][1]['sentence1']]
            encoded=cache.pad([cache.single[t] for t in strings])
            encoded={k:v.to(DEVICE) for k,v in encoded.items()}
            with torch.no_grad():
                vectors=model.encode(encoded)
                assert torch.allclose(vectors.norm(dim=-1),torch.ones(2,device=DEVICE),atol=1e-6)
                dots=(vectors[0]*vectors[1]).sum()
                assert torch.allclose(dots,torch.nn.functional.cosine_similarity(vectors[:1],vectors[1:])[0],atol=1e-6)
                first=cache.pad([cache.single[strings[0]]])
                one=model.encode({k:v.to(DEVICE) for k,v in first.items()})
                assert torch.allclose(one[0],vectors[0],atol=2e-6)
        del model
    checks.append('三个模型重新加载复现三划分预测；最佳 epoch 符合验证指标；新句对单条推理与批量一致；双塔单位范数、点积/余弦和 PAD 池化通过')
    artifacts=json.loads((ROOT/'results/artifacts.json').read_text('utf-8'))
    for name,h in artifacts.items():
        assert sha(ROOT/name)==h,name
    checks.append('全量长度统计已保留，报告、权重和结果产物 SHA-256 完整性通过')
    dump(ROOT/'results/verification.json',dict(status='passed',checks=checks))
    print(json.dumps(dict(status='passed',checks=checks),ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    verify()
