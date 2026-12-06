"""只做与本次数据和产物直接相关的验证，不触发训练。"""
import ast,json
from common import ROOT,rows,digest,metrics
from prepare_data import key
def verify():
    audit=json.loads((ROOT/'results/data_audit.json').read_text(encoding='utf-8'));sets=[]
    for s in ('train','val','test'):
        rs=rows(s);assert len(rs)==len(set(key(r) for r in rs));sets.append(set(key(r) for r in rs))
        assert digest(ROOT/'data'/f'{s}.jsonl')==audit['splits'][s]['sha256']
    assert not(sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
    for p in ROOT.glob('*.py'):ast.parse(p.read_text(encoding='utf-8'))
    y=[r['label'] for r in rows('test')]
    result=json.loads((ROOT/'results/baselines.json').read_text(encoding='utf-8'))
    for s in ('frozen','lora'):result[s]=json.loads((ROOT/'results'/f'{s}.json').read_text(encoding='utf-8'))
    for name,r in result.items():
        assert len(r['predictions'])==len(y)
        assert metrics(y,r['predictions'])==r['test'],name
    print('Verified: split isolation, unique pairs, data hashes, source syntax and all five methods stored test scores.')
if __name__=='__main__':verify()
