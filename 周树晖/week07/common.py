"""数据、BIO 转换和严格实体级指标。位置统一使用 [start, end)。"""
import json
import random
import hashlib
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent
TYPES = ['address', 'book', 'company', 'game', 'government', 'movie', 'name', 'organization', 'position', 'scene']
LABELS = ['O'] + [p + '-' + t for t in TYPES for p in ['B', 'I']]
L2I = {x: i for i, x in enumerate(LABELS)}
SEED = 42
MODEL_ID = 'uer/chinese_roberta_L-2_H-128'
REVISION = '151f4204cbb5784c4126a89a94ef0bb044273ac0'
BASE = Path.home() / '.cache/huggingface/week07-tiny'


def load(path):
    return [json.loads(x) for x in Path(path).read_text('utf-8').splitlines() if x.strip()]


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', 'utf-8')


def save_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), 'utf-8')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tags_of(row):
    tags = [0] * len(row['text'])
    for start, end, typ in row['entities']:
        assert 0 <= start < end <= len(tags)
        assert all(x == 0 for x in tags[start:end]), 'BIO 无法表达重叠实体'
        tags[start] = L2I['B-' + typ]
        tags[start + 1:end] = [L2I['I-' + typ]] * (end - start - 1)
    return tags


def entities_of(tags):
    # 统一容错口径：孤立 I 按新实体起点处理，同时单独统计非法数。
    entities, start, typ = [], None, None
    for i, k in enumerate(list(tags) + [0]):
        s = LABELS[k]
        continuing = s.startswith('I-') and typ == s[2:]
        if start is not None and not continuing:
            entities.append([start, i, typ])
            start, typ = None, None
        if s != 'O' and not continuing:
            start, typ = i, s[2:]
    return entities


def illegal(tags):
    return sum(LABELS[k].startswith('I-') and (i == 0 or LABELS[tags[i-1]][2:] != LABELS[k][2:] or tags[i-1] == 0)
               for i, k in enumerate(tags))


def score(rows, predictions, tag_paths=None):
    counts = {t: Counter(tp=0, gold=0, pred=0) for t in TYPES}
    exact = 0
    for row, pred in zip(rows, predictions, strict=True):
        g, p = set(map(tuple, row['entities'])), set(map(tuple, pred))
        exact += g == p
        for key, spans in [('gold', g), ('pred', p), ('tp', g & p)]:
            for a, b, t in spans:
                assert 0 <= a < b <= len(row['text']) and t in TYPES
                counts[t][key] += 1
    def metrics(c):
        p = c['tp'] / max(1, c['pred'])
        r = c['tp'] / max(1, c['gold'])
        return dict(c, precision=p, recall=r, f1=2*p*r/max(1e-12, p+r))
    total = Counter()
    for c in counts.values():
        total.update(c)
    result = metrics(total)
    result.update(per_type={t: metrics(c) for t, c in counts.items()}, sentence_exact=exact/len(rows), n=len(rows))
    if tag_paths is not None:
        result.update(illegal_positions=sum(map(illegal, tag_paths)), illegal_sentences=sum(illegal(x)>0 for x in tag_paths))
    return result


def seed_all():
    import numpy as np
    import torch
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False


def splits():
    return {s: load(ROOT / 'data' / (s + '.jsonl')) for s in ['train', 'val', 'test']}
