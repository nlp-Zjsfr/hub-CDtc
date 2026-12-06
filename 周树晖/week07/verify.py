"""独立检查数据隔离、CRF 数学实现、指标和保存模型的重新加载。"""
import itertools
import json
import re
import torch
from common import ROOT, LABELS, dump, load, sha, splits, tags_of, entities_of, illegal, score, seed_all
from crf import CRF
from models import constraints, hard_decode
from predict import restore
from train import predict, rule_predict


def verify():
    seed_all()
    checks = []
    data = splits()
    keys = {s:{re.sub(r'\s+','',r['text']) for r in rows} for s,rows in data.items()}
    assert not keys['train'] & keys['val'] and not keys['train'] & keys['test'] and not keys['val'] & keys['test']
    for rows in data.values():
        for row in rows:
            assert entities_of(tags_of(row)) == row['entities']
            assert illegal(tags_of(row)) == 0
    checks.append('切分无重复、全部金标 BIO/位置无损往返、无非法金标')
    manifest = json.loads((ROOT/'data/manifest.json').read_text('utf-8'))
    for name,h in manifest['sha256'].items():
        assert sha(ROOT/'data'/name) == h
    checks.append('原始和固定切分数据 SHA-256 一致')
    # 3 标签、长度 3，枚举 27 条路径，独立验证 logZ 和 Viterbi。
    crf = CRF(3).double()
    emissions = torch.randn(1,3,3,dtype=torch.double)
    mask = torch.ones(1,3,dtype=torch.bool)
    paths = list(itertools.product(range(3),repeat=3))
    scores = []
    for path in paths:
        s = crf.start_transitions[path[0]] + crf.end_transitions[path[-1]]
        s = s + sum(emissions[0,i,k] for i,k in enumerate(path)) + sum(crf.transitions[a,b] for a,b in zip(path,path[1:]))
        scores.append(s)
    brute = torch.logsumexp(torch.stack(scores),0)
    assert torch.allclose(crf._forward_algorithm(emissions,mask)[0],brute,atol=1e-10)
    assert crf.decode(emissions,mask)[0] == list(paths[torch.stack(scores).argmax()])
    tags = torch.tensor([paths[0]])
    assert torch.allclose(crf.neg_log_likelihood(emissions,tags,mask),brute-scores[0],atol=1e-10)
    crf.neg_log_likelihood(emissions,tags,mask).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in crf.parameters())
    padded = torch.cat([emissions,torch.randn(1,2,3,dtype=torch.double)*100],dim=1)
    pmask = torch.tensor([[1,1,1,0,0]],dtype=torch.bool)
    assert crf.decode(padded,pmask) == crf.decode(emissions,mask)
    assert torch.allclose(crf._forward_algorithm(padded,pmask),crf._forward_algorithm(emissions,mask))
    checks.append('CRF logZ、金标损失、Viterbi 与穷举一致，梯度有限且 PAD 不改变结果')
    invalid = torch.full((2,3,len(LABELS)),-5.)
    invalid[:,:,2] = 10
    decoded = hard_decode(invalid,torch.ones(2,3,dtype=torch.bool))
    assert all(illegal(p)==0 for p in decoded)
    checks.append('对偏好非法 I 开头的构造分数，硬约束仍返回合法路径')
    # 手算一条 TP、一条错类型：P=R=F1=0.5。
    toy = [dict(text='甲乙丙丁',entities=[[0,1,'name'],[2,4,'company']])]
    m = score(toy,[[[0,1,'name'],[2,4,'address']]])
    assert m['f1'] == .5 and m['precision'] == .5 and m['recall'] == .5 and m['tp']==1
    checks.append('严格实体指标通过手算反例：边界正确但类型错误不算 TP')
    metrics = json.loads((ROOT/'results/metrics.json').read_text('utf-8'))
    for name,reported in metrics.items():
        pred = load(ROOT/'results'/(name+'_predictions.jsonl'))
        assert [p['id'] for p in pred] == [r['id'] for r in data['test']]
        tags = [p['tags'] for p in pred] if 'tags' in pred[0] else None
        actual = score(data['test'],[p['entities'] for p in pred],tags)
        for k in actual:
            assert actual[k] == reported[k], (name,k)
        if name.endswith('_hard'):
            assert actual['illegal_positions']==0
    checks.append('九组全量预测独立重算指标一致，四组硬约束非法数全部为零')
    vocab = json.loads((ROOT/'models/vocab.json').read_text('utf-8'))
    assert set(vocab)-{'<PAD>','<UNK>'} == set(''.join(r['text'] for r in data['train']))
    rows = data['test'][:32]
    for name in ['lstm_linear','lstm_crf','tiny_linear','tiny_crf']:
        model,batcher = restore(name)
        for hard in [False,True]:
            key = name + ('_hard' if hard else '')
            pred,tags,_ = predict(model,rows,batcher,hard)
            original = load(ROOT/'results'/(key+'_predictions.jsonl'))[:32]
            assert pred == [p['entities'] for p in original] and tags == [p['tags'] for p in original],key
        # 同一样本独立推理和包含较长 PAD 的批次推理应产生相同标签。
        short = min(rows,key=lambda r:len(r['text']))
        long = max(rows,key=lambda r:len(r['text']))
        solo = predict(model,[short],batcher)[1][0]
        batched = predict(model,[short,long],batcher)[1][0]
        assert solo == batched,name
        assert predict(model,[dict(text=short['text'])],batcher)[1][0] == solo,name
        if name.startswith('tiny'):
            assert len(batcher.encode('甲 乙ABC')[1])==len('甲 乙ABC')
        del model
    lexicon = json.loads((ROOT/'models/dictionary.json').read_text('utf-8'))
    assert rule_predict(data['test'],lexicon) == [p['entities'] for p in load(ROOT/'results/dictionary_predictions.jsonl')]
    checks.append('四组 checkpoint 重新加载复现预测，独立/批量 PAD 结果一致，词典全量复现；训练字表无泄漏')
    artifacts = json.loads((ROOT/'results/artifacts.json').read_text('utf-8'))
    for name,h in artifacts.items():
        assert sha(ROOT/name)==h,name
    checks.append('报告及全部记录产物 SHA-256 完整性通过')
    dump(ROOT/'results/verification.json',dict(status='passed',checks=checks))
    print(json.dumps(dict(status='passed',checks=checks),ensure_ascii=False,indent=2),flush=True)


if __name__ == '__main__':
    verify()
