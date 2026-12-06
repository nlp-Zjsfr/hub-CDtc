"""下载官方数据，去重后固定切分；验证/测试不参与词表、词典构建。"""
import io
import random
import re
import zipfile
from collections import Counter
import requests
from common import ROOT, SEED, dump, load, save_rows, sha, tags_of, entities_of

URL = 'https://storage.googleapis.com/cluebenchmark/tasks/cluener_public.zip'


def prepare():
    folder = ROOT / 'data'
    folder.mkdir(exist_ok=True)
    if not all((folder / ('source_' + s + '.json')).exists() for s in ['train', 'dev']):
        r = requests.get(URL, timeout=120)
        r.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            for s in ['train', 'dev']:
                (folder / ('source_' + s + '.json')).write_bytes(z.read(s + '.json'))
    seen, removed, pools = set(), Counter(), {}
    # 训练来源优先；官方 dev 中出现过的相同文本不进入最终评测。
    for split in ['train', 'dev']:
        rows = []
        for i, r in enumerate(load(folder / ('source_' + split + '.json'))):
            key = re.sub(r'\s+', '', r['text'])
            if key in seen:
                removed[split] += 1
                continue
            seen.add(key)
            ent = []
            for typ, mentions in r['label'].items():
                for mention, spans in mentions.items():
                    for a, b in spans:
                        assert r['text'][a:b+1] == mention
                        ent.append([a, b+1, typ])
            ent = sorted(set(map(tuple,ent)))
            if any(a2 < b1 for (_,b1,_),(a2,_,_) in zip(ent,ent[1:])):
                removed[split+'_overlap'] += 1
                continue
            row = dict(id=f'{split}-{i:05d}', text=r['text'], entities=[list(e) for e in ent])
            assert entities_of(tags_of(row)) == row['entities']
            rows.append(row)
        random.Random(SEED).shuffle(rows)
        pools[split] = rows
    selected = dict(train=pools['train'][500:4500], val=pools['train'][:500], test=pools['dev'])
    for s, rows in selected.items():
        save_rows(folder / (s+'.jsonl'), rows)
    dump(folder / 'manifest.json', dict(source_url=URL, seed=SEED, original={s:len(load(folder/('source_'+s+'.json'))) for s in ['train','dev']},
         removed_duplicates=dict(removed), counts={s:len(v) for s,v in selected.items()},
         max_chars={s:max(len(r['text']) for r in v) for s,v in selected.items()},
         entities={s:dict(Counter(e[2] for r in v for e in r['entities'])) for s,v in selected.items()},
         sha256={f.name:sha(f) for f in folder.glob('*') if f.name != 'manifest.json'}))
    print({s:len(v) for s,v in selected.items()}, flush=True)


if __name__ == '__main__':
    prepare()
