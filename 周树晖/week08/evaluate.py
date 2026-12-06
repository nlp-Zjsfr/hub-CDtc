from common import splits,seed_all
from data import Encodings
from train import evaluate_all

if __name__=='__main__':
    seed_all()
    data=splits()
    evaluate_all(data,Encodings(data))
    from report import report
    report()
