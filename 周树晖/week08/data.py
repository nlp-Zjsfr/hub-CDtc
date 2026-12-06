"""预分词、动态 padding 和可审计的训练集三元组。"""
from collections import defaultdict,Counter
import random
import numpy as np
import torch
from transformers import AutoTokenizer
from common import ROOT,CONFIG,SEED,pair_key,normalized,dump


def build_triplets(rows):
    rng=random.Random(SEED)
    negatives=defaultdict(list)
    positive_graph=defaultdict(set)
    texts=sorted({r[k] for r in rows for k in ['sentence1','sentence2']})
    parent={normalized(t):normalized(t) for t in texts}
    def find(x):
        while parent[x]!=x:
            parent[x]=parent[parent[x]]
            x=parent[x]
        return x
    for r in rows:
        a,b=r['sentence1'],r['sentence2']
        if r['label']==0:
            negatives[a].append(b)
            negatives[b].append(a)
        else:
            positive_graph[a].add(b)
            positive_graph[b].add(a)
            x,y=find(normalized(a)),find(normalized(b))
            parent[x]=y
    triples=[]
    stats=Counter()
    for r in rows:
        if r['label']!=1:
            continue
        a,p=r['sentence1'],r['sentence2']
        valid=lambda n:find(normalized(n))!=find(normalized(a)) and normalized(n)!=normalized(p)
        candidates=sorted({n for n in negatives[a] if valid(n)})
        source='annotated_negative'
        if candidates:
            n=rng.choice(candidates)
        else:
            # 随机回退仍是伪负例；排除所有已知正例连通分量，但无法证明语义不相似。
            source='random_unlabeled_negative'
            for _ in range(10000):
                n=rng.choice(texts)
                if valid(n):
                    break
            else:
                raise ValueError('没有可用的训练负例')
        triples.append(dict(id=r['id'],anchor=a,positive=p,negative=n,negative_source=source))
        stats[source]+=1
    return triples,dict(stats)


class Encodings:
    def __init__(self,all_rows,write_audit=True):
        self.tokenizer=AutoTokenizer.from_pretrained(str(ROOT/'models/tokenizer'),use_fast=True)
        self.tokenizer.deprecation_warnings['Asking-to-pad-a-fast-tokenizer']=True
        texts=sorted({r[k] for rows in all_rows.values() for r in rows for k in ['sentence1','sentence2']})
        enc=self.tokenizer(texts,truncation=False,padding=False)
        self.single={t:{k:enc[k][i][:CONFIG['max_single']] for k in enc} for i,t in enumerate(texts)}
        # 通过标准 tokenizer 的 truncation 保证尾部 SEP，而非简单裁掉尾部。
        long=[t for t in texts if len(self.single[t]['input_ids'])==CONFIG['max_single']]
        for t in long:
            self.single[t]=dict(self.tokenizer(t,truncation=True,max_length=CONFIG['max_single']))
        self.pairs={}
        for rows in all_rows.values():
            a=[r['sentence1'] for r in rows]
            b=[r['sentence2'] for r in rows]
            pairs=self.tokenizer(a,b,truncation=True,max_length=CONFIG['max_pair'],padding=False)
            for i,r in enumerate(rows):
                self.pairs[(r['sentence1'],r['sentence2'])]={k:pairs[k][i] for k in pairs}
        audit={}
        for split,rows in all_rows.items():
            # 未截断长度来自单句的完整 token 数，句对长度=两句之和-1（共用一个 CLS）。
            length={t:len(enc['input_ids'][i]) for i,t in enumerate(texts)}
            singles=[length[r[k]] for r in rows for k in ['sentence1','sentence2']]
            pair_lengths=[length[r['sentence1']]+length[r['sentence2']]-1 for r in rows]
            audit[split]=dict(single_token_percentiles=np.percentile(singles,[50,95,99,100]).tolist(),
                              pair_token_percentiles=np.percentile(pair_lengths,[50,95,99,100]).tolist(),
                              truncated_single_sentences=sum(n>CONFIG['max_single'] for n in singles),
                              truncated_pairs=sum(n>CONFIG['max_pair'] for n in pair_lengths))
        if write_audit:
            dump(ROOT/'data/tokenization.json',audit)

    def pad(self,items):
        return dict(self.tokenizer.pad(items,padding=True,return_tensors='pt'))

    def collate_pairs(self,rows,method):
        out={}
        if method=='cross':
            out['pair']=self.pad([self.pairs[(r['sentence1'],r['sentence2'])] for r in rows])
        else:
            out['a']=self.pad([self.single[r['sentence1']] for r in rows])
            out['b']=self.pad([self.single[r['sentence2']] for r in rows])
        if 'label' in rows[0]:
            out['labels']=torch.tensor([r['label'] for r in rows],dtype=torch.long)
        return out

    def collate_triplets(self,rows):
        return {k:self.pad([self.single[r[field]] for r in rows]) for k,field in [('a','anchor'),('p','positive'),('n','negative')]}
