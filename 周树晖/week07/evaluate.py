"""不重训，重新加载四组 checkpoint 统一评估。"""
import json
from common import ROOT, splits
from train import evaluate_all


if __name__ == '__main__':
    data = splits()
    vocab = json.loads((ROOT/'models/vocab.json').read_text('utf-8'))
    training = json.loads((ROOT/'results/training.json').read_text('utf-8'))
    evaluate_all(data,vocab,training)
    from report import report
    report()
