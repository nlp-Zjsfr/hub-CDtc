"""字符 BiLSTM / 预训练 Tiny-RoBERTa，共用字符级线性头与 CRF。"""
import torch
from torch import nn
from transformers import AutoModel, AutoConfig, AutoTokenizer
from common import BASE, LABELS, ROOT
from crf import CRF


def constraints():
    trans = torch.ones(len(LABELS), len(LABELS), dtype=torch.bool)
    start = torch.tensor([not x.startswith('I-') for x in LABELS])
    for j, cur in enumerate(LABELS):
        if cur.startswith('I-'):
            for i, prev in enumerate(LABELS):
                trans[i,j] = prev in ['B-'+cur[2:], 'I-'+cur[2:]]
    return trans, start


def hard_decode(emissions, mask, crf=None):
    # 使用课程 CRF 的 Viterbi；线性头对应转移分数全为零的约束解码。
    decoder = CRF(len(LABELS)).to(emissions.device)
    with torch.no_grad():
        for p in decoder.parameters():
            p.zero_()
        if crf is not None:
            decoder.load_state_dict(crf.state_dict())
        trans, start = constraints()
        decoder.constraint.copy_(trans)
        decoder.start_constraint.copy_(start)
    return decoder.decode(emissions.float(), mask)


class Tagger(nn.Module):
    def __init__(self, architecture, vocab_size, use_crf, pretrained=True):
        super().__init__()
        self.architecture = architecture
        if architecture == 'tiny':
            self.encoder = AutoModel.from_pretrained(str(BASE), add_pooling_layer=False) if pretrained else AutoModel.from_config(AutoConfig.from_pretrained(str(ROOT/'models/tiny_config')), add_pooling_layer=False)
            dim = self.encoder.config.hidden_size
        else:
            self.embedding = nn.Embedding(vocab_size, 128, padding_idx=0)
            self.encoder = nn.LSTM(128, 128, batch_first=True, bidirectional=True)
            dim = 256
        self.dropout = nn.Dropout(.2)
        self.head = nn.Linear(dim, len(LABELS))
        self.crf = CRF(len(LABELS)) if use_crf else None

    def forward(self, batch):
        if self.architecture == 'tiny':
            hidden = self.encoder(input_ids=batch['ids'], attention_mask=batch['attention'], return_dict=True).last_hidden_state
            hidden = hidden.gather(1, batch['positions'].unsqueeze(-1).expand(-1,-1,hidden.size(-1)))
        else:
            emb = self.dropout(self.embedding(batch['ids']))
            packed = nn.utils.rnn.pack_padded_sequence(emb, batch['mask'].sum(1).cpu(), batch_first=True, enforce_sorted=False)
            output, _ = self.encoder(packed)
            hidden, _ = nn.utils.rnn.pad_packed_sequence(output, batch_first=True)
        return self.head(self.dropout(hidden))

    def loss(self, emissions, batch):
        if self.crf is not None:
            return self.crf.neg_log_likelihood(emissions.float(), batch['labels'].clamp_min(0), batch['mask'])
        return nn.functional.cross_entropy(emissions.flatten(0,1), batch['labels'].flatten(), ignore_index=-100)


class Batcher:
    def __init__(self, architecture, vocab):
        self.architecture, self.vocab = architecture, vocab
        tokenizer_path = ROOT/'models/tokenizer' if (ROOT/'models/tokenizer').exists() else BASE
        self.tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path), use_fast=True) if architecture == 'tiny' else None
        self.cache = {}

    def encode(self, text):
        if text in self.cache:
            return self.cache[text]
        if self.tokenizer is None:
            result = ([self.vocab.get(c,1) for c in text], list(range(len(text))))
        else:
            ids, positions = [self.tokenizer.cls_token_id], []
            for char in text:
                # 每个原始字符保留位置；空白没有 token 时使用 UNK，绝不删除原文字符。
                pieces = self.tokenizer.encode(char, add_special_tokens=False) or [self.tokenizer.unk_token_id]
                positions.append(len(ids))
                ids.extend(pieces)
            ids.append(self.tokenizer.sep_token_id)
            assert len(ids) <= 512, '禁止静默截断实体'
            result = ids, positions
        self.cache[text] = result
        return result

    def __call__(self, rows):
        from common import tags_of
        encoded = [self.encode(r['text']) for r in rows]
        b, n, t = len(rows), max(len(r['text']) for r in rows), max(len(x[0]) for x in encoded)
        result = dict(ids=torch.zeros(b,t,dtype=torch.long), attention=torch.zeros(b,t,dtype=torch.long), positions=torch.zeros(b,n,dtype=torch.long),
                      labels=torch.full((b,n),-100,dtype=torch.long), mask=torch.zeros(b,n,dtype=torch.bool))
        for i, (r, (ids, pos)) in enumerate(zip(rows,encoded)):
            result['ids'][i,:len(ids)] = torch.tensor(ids)
            result['attention'][i,:len(ids)] = 1
            result['positions'][i,:len(pos)] = torch.tensor(pos)
            if 'entities' in r:
                result['labels'][i,:len(pos)] = torch.tensor(tags_of(r))
            result['mask'][i,:len(pos)] = True
        return result
