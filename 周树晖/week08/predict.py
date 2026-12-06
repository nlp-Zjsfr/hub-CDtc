"""对新句对进行离线匹配，阈值直接从 checkpoint 读取。"""
import argparse
import json
import torch
from transformers import AutoTokenizer
from common import ROOT,CONFIG,seed_all
from train import restore,DEVICE


@torch.no_grad()
def match(model,a,b,threshold):
    tok=AutoTokenizer.from_pretrained(str(ROOT/'models/tokenizer'),use_fast=True)
    model.eval()
    if model.method=='cross':
        encoded=tok(a,b,truncation=True,max_length=CONFIG['max_pair'],return_tensors='pt')
        logits=model({'pair':{k:v.to(DEVICE) for k,v in encoded.items()}})[0]
        return dict(label=int(logits.argmax()),score=float(logits.softmax(-1)[1]),score_kind='positive_probability',decision='argmax')
    encs=[]
    for text in [a,b]:
        encoded=tok(text,truncation=True,max_length=CONFIG['max_single'],return_tensors='pt')
        encs.append({k:v.to(DEVICE) for k,v in encoded.items()})
    u,v=[model.encode(e) for e in encs]
    cosine=float((u*v).sum())
    return dict(label=int(cosine>=threshold),score=cosine,score_kind='cosine',threshold=threshold)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--sentence1',required=True)
    parser.add_argument('--sentence2',required=True)
    parser.add_argument('--method',choices=['bi_cosine','bi_triplet','cross'],default='cross')
    args=parser.parse_args()
    seed_all()
    model,ckpt=restore(args.method)
    print(json.dumps(dict(method=args.method,**match(model,args.sentence1,args.sentence2,ckpt['threshold'])),ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
