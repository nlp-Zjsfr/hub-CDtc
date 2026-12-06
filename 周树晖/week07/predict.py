"""加载保存的模型，对任意文本输出实体和字符位置。"""
import argparse
import json
import torch
from common import ROOT, seed_all
from train import DEVICE, predict, rule_predict
from models import Tagger, Batcher


def restore(method):
    vocab = json.loads((ROOT/'models/vocab.json').read_text('utf-8'))
    name = method.removesuffix('_hard')
    architecture = name.split('_')[0]
    model = Tagger(architecture,len(vocab),'_crf' in name,pretrained=False).to(DEVICE)
    model.load_state_dict(torch.load(ROOT/'models'/(name+'.pt'),map_location=DEVICE,weights_only=True))
    return model,Batcher(architecture,vocab)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--text',required=True)
    parser.add_argument('--method',default='selected')
    args = parser.parse_args()
    seed_all()
    method = args.method
    if method == 'selected':
        method = json.loads((ROOT/'results/selection.json').read_text('utf-8'))['method']
    rows = [dict(text=args.text)]
    if method == 'dictionary':
        entities = rule_predict(rows,json.loads((ROOT/'models/dictionary.json').read_text('utf-8')))[0]
    else:
        model,batcher = restore(method)
        entities = predict(model,rows,batcher,method.endswith('_hard'))[0][0]
    print(json.dumps(dict(method=method,text=args.text,entities=[dict(start=a,end=b,type=t,text=args.text[a:b]) for a,b,t in entities]),ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
