"""复用随课 LCQMC，清除冲突与无序句对重复，保留原始文本。"""
from collections import Counter,defaultdict
import shutil
from common import ROOT,COURSE,CONFIG,dump,load,save_rows,sha,pair_key,normalized


def prepare():
    raw=ROOT/'data/source'
    raw.mkdir(parents=True,exist_ok=True)
    sources=dict(train='lcqmc/train_sample_30k.jsonl',validation='lcqmc/validation.jsonl',test='lcqmc/test.jsonl',afqmc_transfer='afqmc/validation.jsonl')
    pools={}
    for split,rel in sources.items():
        dest=raw/(split+'.jsonl')
        if not dest.exists():
            shutil.copyfile(COURSE/'code/data'/rel,dest)
        pools[split]=load(dest)
    seen=set()
    cleaned={}
    audit={}
    # 测试优先保留，验证其次，训练剔除与两者的相同句对；顺序不是训练顺序。
    for split in ['test','validation','train']:
        groups=defaultdict(list)
        for i,r in enumerate(pools[split]):
            assert r['label'] in [0,1] and r['sentence1'].strip() and r['sentence2'].strip()
            groups[pair_key(r)].append((i,r))
        kept=[]
        stats=Counter(original=len(pools[split]))
        for key,items in groups.items():
            if len({r['label'] for _,r in items})>1:
                stats['conflicting_pairs']+=1
                stats['conflicting_rows']+=len(items)
                continue
            if key in seen:
                stats['cross_split_rows_removed']+=len(items)
                continue
            stats['within_split_duplicate_rows']+=len(items)-1
            i,r=items[0]
            kept.append(dict(id=f'lcqmc-{split}-{i:05d}',**r))
            seen.add(key)
        cleaned[split]=kept
        stats['kept']=len(kept)
        stats['labels']=dict(Counter(r['label'] for r in kept))
        audit[split]=dict(stats)
        save_rows(ROOT/'data'/(split+'.jsonl'),kept)
    train_keys={pair_key(r) for r in cleaned['train']}
    transfer=[]
    transfer_seen=set()
    for i,r in enumerate(pools['afqmc_transfer']):
        key=pair_key(r)
        if key not in train_keys and key not in transfer_seen:
            transfer_seen.add(key)
            transfer.append(dict(id=f'afqmc-validation-{i:05d}',**r))
    save_rows(ROOT/'data/afqmc_transfer.jsonl',transfer)
    audit['afqmc_transfer']=dict(original=len(pools['afqmc_transfer']),kept=len(transfer),labels=dict(Counter(r['label'] for r in transfer)))
    # 单句重用不等于句对泄漏，显式报告，说明这是 pair-disjoint 而非 sentence-disjoint 协议。
    sentences={s:{normalized(r[k]) for r in rows for k in ['sentence1','sentence2']} for s,rows in cleaned.items()}
    overlap={f'{a}_{b}':len(sentences[a]&sentences[b]) for a,b in [('train','validation'),('train','test'),('validation','test')]}
    dump(ROOT/'data/manifest.json',dict(source='随课 code/data；原下载脚本为 C-MTEB/LCQMC、clue/afqmc',sources=sources,audit=audit,
         sentence_overlap=overlap,sha256={str(f.relative_to(ROOT/'data')).replace('\\','/'):sha(f) for f in (ROOT/'data').rglob('*.jsonl')}))
    dump(ROOT/'config.json',CONFIG)
    print(audit,flush=True)


if __name__=='__main__':
    prepare()
