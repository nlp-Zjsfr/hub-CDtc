"""沿用第六周 common/data.py 的去泄漏原则，改接 BQ 金融句对。"""
import collections,json,random,unicodedata
from pathlib import Path
from common import ROOT,CFG,save,digest
SOURCE=ROOT.parent.parent/'第八周 匹配任务/week8-文本匹配/week8-文本匹配/code/data/bq_corpus'
def key(r):
    return tuple(sorted(''.join(unicodedata.normalize('NFKC',r[k]).split()) for k in ('sentence1','sentence2')))
def prepare():
    if not SOURCE.is_dir():
        audit=json.loads((ROOT/'results/data_audit.json').read_text(encoding='utf-8'))
        for split in ('train','val','test'):
            assert digest(ROOT/'data'/f'{split}.jsonl')==audit['splits'][split]['sha256'], 'Bundled data fingerprint mismatch'
        print('Course source directory unavailable; verified and reused bundled data.')
        return
    names={'train':'train_sample_10k.jsonl','val':'validation.jsonl','test':'test.jsonl'}
    raw={s:[json.loads(x) for x in (SOURCE/f).read_text(encoding='utf-8-sig').splitlines() if x.strip()] for s,f in names.items()}
    labels=collections.defaultdict(set)
    for rs in raw.values():
        for r in rs:labels[key(r)].add(r['label'])
    conflicts={k for k,v in labels.items() if len(v)>1}
    seen=set();audit={'dataset':'BQ Corpus, course-provided sample; original source FinanceMTEB/bq_corpus','seed':CFG['seed'],'conflicting_pairs_removed':len(conflicts),'splits':{}}
    (ROOT/'data').mkdir(exist_ok=True)
    for s,rs in raw.items():
        clean=[]
        for r in rs:
            k=key(r)
            if k in seen or k in conflicts or r['label'] not in (0,1):continue
            seen.add(k);clean.append(r)
        rng=random.Random(CFG['seed']);n=CFG[s+'_size'];chosen=[]
        for c in (0,1):
            pool=[r for r in clean if r['label']==c]
            assert len(pool)>=n//2
            chosen+=rng.sample(pool,n//2)
        rng.shuffle(chosen)
        for i,r in enumerate(chosen):r['id']=f'{s}-{i:04d}'
        p=ROOT/'data'/f'{s}.jsonl';p.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in chosen),encoding='utf-8')
        audit['splits'][s]={'source_file':names[s],'source_sha256':digest(SOURCE/names[s]),'raw_samples':len(rs),'after_global_dedup':len(clean),'samples':len(chosen),'labels':dict(collections.Counter(r['label'] for r in chosen)),'sha256':digest(p)}
    audit['policy']='Remove conflicting labels globally; normalized unordered pair dedup in train/val/test priority; balanced fixed-seed sampling. No test scores used for selection.'
    save('results/data_audit.json',audit)
if __name__=='__main__':prepare()
