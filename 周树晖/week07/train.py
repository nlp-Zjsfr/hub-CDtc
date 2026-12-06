"""统一训练、验证选模、测试流程。测试只在全部训练结束后运行。"""
import time
import math
from collections import Counter, defaultdict
import torch
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup
from common import ROOT, SEED, LABELS, dump, save_rows, splits, score, seed_all, entities_of
from models import Tagger, Batcher, hard_decode

EPOCHS = 8
BATCH = 32
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def move(batch):
    return {k:v.to(DEVICE) for k,v in batch.items()}


@torch.no_grad()
def predict(model, rows, batcher, hard=False):
    model.eval()
    paths = []
    start = time.perf_counter()
    if DEVICE == 'cuda':
        torch.cuda.synchronize()
        start = time.perf_counter()
    for batch in DataLoader(rows, batch_size=BATCH, collate_fn=batcher):
        batch = move(batch)
        emissions = model(batch)
        if hard:
            paths.extend(hard_decode(emissions, batch['mask'], model.crf))
        elif model.crf is not None:
            paths.extend(model.crf.decode(emissions.float(), batch['mask']))
        else:
            paths.extend([x[:n].tolist() for x,n in zip(emissions.argmax(-1).cpu(), batch['mask'].sum(1).tolist())])
    if DEVICE == 'cuda':
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    pred = [entities_of(p) for p in paths]
    return pred, paths, elapsed


def train_one(name, architecture, crf, data, vocab):
    seed_all()
    model = Tagger(architecture, len(vocab), crf).to(DEVICE)
    batcher = Batcher(architecture, vocab)
    # 预编码同时检查所有输入长度；不截断，不让预处理时间混入训练比较。
    for rows in data.values():
        for row in rows:
            batcher.encode(row['text'])
    generator = torch.Generator().manual_seed(SEED)
    loader = DataLoader(data['train'], batch_size=BATCH, shuffle=True, generator=generator, collate_fn=batcher)
    encoder, head, enc_no_decay, head_no_decay = [], [], [], []
    for n,p in model.named_parameters():
        is_encoder = architecture == 'tiny' and n.startswith('encoder.')
        decay = p.ndim > 1 and 'LayerNorm' not in n
        group = (encoder if decay else enc_no_decay) if is_encoder else (head if decay else head_no_decay)
        group.append(p)
    lr = 3e-4 if architecture == 'tiny' else 1e-3
    head_lr = 1.5e-3 if architecture == 'tiny' else lr
    opt = torch.optim.AdamW([dict(params=encoder,lr=lr,weight_decay=.01), dict(params=enc_no_decay,lr=lr,weight_decay=0),
                             dict(params=head,lr=head_lr,weight_decay=.01),dict(params=head_no_decay,lr=head_lr,weight_decay=0)])
    total = len(loader)*EPOCHS
    scheduler = get_linear_schedule_with_warmup(opt, math.ceil(total*.1), total)
    history, best, best_epoch = [], -1, None
    if DEVICE == 'cuda':
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    start = time.perf_counter()
    path = ROOT / 'models' / (name+'.pt')
    for epoch in range(1,EPOCHS+1):
        model.train()
        loss_sum, count = 0., 0
        for batch in loader:
            batch = move(batch)
            opt.zero_grad(set_to_none=True)
            loss = model.loss(model(batch),batch)
            assert torch.isfinite(loss), '非有限损失'
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            scheduler.step()
            n = batch['ids'].size(0)
            loss_sum += loss.item()*n
            count += n
        pred, tags, _ = predict(model,data['val'],batcher)
        metrics = score(data['val'],pred,tags)
        record = dict(epoch=epoch, train_loss=loss_sum/count, val_f1=metrics['f1'], val_precision=metrics['precision'], val_recall=metrics['recall'])
        history.append(record)
        print(name,record,flush=True)
        if metrics['f1'] > best:
            best, best_epoch = metrics['f1'], epoch
            torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},path)
    if DEVICE == 'cuda':
        torch.cuda.synchronize()
    result = dict(architecture=architecture,crf=crf,epochs=EPOCHS,best_epoch=best_epoch,best_val_f1=best,
                  learning_rate=lr,head_learning_rate=head_lr,parameters=sum(p.numel() for p in model.parameters()),
                  training_and_validation_seconds=time.perf_counter()-start,
                  peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2 if DEVICE=='cuda' else None,history=history)
    dump(ROOT / 'results' / (name+'_training.json'),result)
    del model,opt
    if DEVICE=='cuda':
        torch.cuda.empty_cache()
    return result


def dictionary(train):
    counts = defaultdict(Counter)
    for row in train:
        for a,b,t in row['entities']:
            counts[row['text'][a:b]][t] += 1
    return {s:sorted(c,key=lambda t:(-c[t],t))[0] for s,c in counts.items()}


def rule_predict(rows, lexicon):
    output = []
    by_first = defaultdict(list)
    for s,t in lexicon.items():
        by_first[s[0]].append((s,t))
    for values in by_first.values():
        values.sort(key=lambda x:(-len(x[0]),x[0]))
    for row in rows:
        text, pos, entities = row['text'], 0, []
        while pos < len(text):
            hit = next(((s,t) for s,t in by_first[text[pos]] if text.startswith(s,pos)),None)
            if hit:
                s,t = hit
                entities.append([pos,pos+len(s),t])
                pos += len(s)
            else:
                pos += 1
        output.append(entities)
    return output


def evaluate_all(data, vocab, training):
    results = {}
    lexicon = dictionary(data['train'])
    dump(ROOT/'models/dictionary.json',lexicon)
    start = time.perf_counter()
    pred = rule_predict(data['test'],lexicon)
    results['dictionary'] = score(data['test'],pred)
    results['dictionary']['inference_seconds'] = time.perf_counter()-start
    results['dictionary']['val_f1'] = score(data['val'],rule_predict(data['val'],lexicon))['f1']
    save_rows(ROOT/'results/dictionary_predictions.jsonl',[dict(id=r['id'],entities=p) for r,p in zip(data['test'],pred)])
    for name, info in training.items():
        seed_all()
        model = Tagger(info['architecture'],len(vocab),info['crf'],pretrained=False).to(DEVICE)
        model.load_state_dict(torch.load(ROOT/'models'/(name+'.pt'),map_location=DEVICE,weights_only=True))
        batcher = Batcher(info['architecture'],vocab)
        # 缓存预热与一个 batch 的设备预热，不计入批处理推理耗时。
        for row in data['test']:
            batcher.encode(row['text'])
        predict(model,data['test'][:BATCH],batcher)
        for hard in [False,True]:
            method = name + ('_hard' if hard else '')
            vp,vt,_ = predict(model,data['val'],batcher,hard)
            val_f1 = score(data['val'],vp,vt)['f1']
            pred,tags,elapsed = predict(model,data['test'],batcher,hard)
            results[method] = dict(score(data['test'],pred,tags),inference_seconds=elapsed,training=info,val_f1=val_f1)
            save_rows(ROOT/'results'/(method+'_predictions.jsonl'),[dict(id=r['id'],entities=p,tags=t) for r,p,t in zip(data['test'],pred,tags)])
        del model
    dump(ROOT/'results/metrics.json',results)
    print('FINAL', {n:round(v['f1'],4) for n,v in results.items()},flush=True)


def run():
    seed_all()
    data = splits()
    vocab = {'<PAD>':0,'<UNK>':1}
    vocab.update({c:i+2 for i,c in enumerate(sorted(set(''.join(r['text'] for r in data['train']))))})
    (ROOT/'models').mkdir(exist_ok=True)
    dump(ROOT/'models/vocab.json',vocab)
    from transformers import AutoConfig, AutoTokenizer
    from common import BASE
    AutoConfig.from_pretrained(str(BASE)).save_pretrained(ROOT/'models/tiny_config')
    AutoTokenizer.from_pretrained(str(BASE)).save_pretrained(ROOT/'models/tokenizer')
    training = {}
    for architecture in ['lstm','tiny']:
        for crf in [False,True]:
            name = architecture + ('_crf' if crf else '_linear')
            training[name] = train_one(name,architecture,crf,data,vocab)
    dump(ROOT/'results/training.json',training)
    evaluate_all(data,vocab,training)


if __name__ == '__main__':
    run()
