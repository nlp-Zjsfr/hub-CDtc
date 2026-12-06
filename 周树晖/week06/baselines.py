"""改编第六周 TF-IDF/LinearSVC 路线；句对改为对称差异与交互特征。"""
import time,joblib
import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from common import ROOT,rows,metrics,save
def jaccard(r):
    a,b=set(r['sentence1']),set(r['sentence2']);return len(a&b)/max(len(a|b),1)
def features(vec,rs):
    a=vec.transform([r['sentence1'] for r in rs]);b=vec.transform([r['sentence2'] for r in rs])
    return hstack([abs(a-b),a.multiply(b)]).tocsr()
def run():
    tr,va,te=[rows(s) for s in ('train','val','test')];yv=[r['label'] for r in va];yt=[r['label'] for r in te]
    scores=np.array([jaccard(r) for r in va]);start=time.perf_counter()
    threshold=max(np.linspace(0,1,101),key=lambda t:metrics(yv,(scores>=t).astype(int))['macro_f1'])
    result={'jaccard':{'selection':{'threshold':float(threshold)},'fit_seconds':time.perf_counter()-start,'test':metrics(yt,[int(jaccard(r)>=threshold) for r in te]),'predictions':[int(jaccard(r)>=threshold) for r in te]}}
    start=time.perf_counter();vec=TfidfVectorizer(analyzer='char',ngram_range=(1,3),min_df=2,max_features=30000,sublinear_tf=True)
    vec.fit([r[k] for r in tr for k in ('sentence1','sentence2')]);X=features(vec,tr);V=features(vec,va);T=features(vec,te);feature_s=time.perf_counter()-start
    (ROOT/'models').mkdir(exist_ok=True)
    for name,klass in [('tfidf_lr',LogisticRegression),('tfidf_svm',LinearSVC)]:
        start=time.perf_counter();best=None
        for C in (.5,2.):
            m=klass(C=C,max_iter=2000,random_state=42);m.fit(X,[r['label'] for r in tr]);f=metrics(yv,m.predict(V))['macro_f1']
            if best is None or f>best[0]:best=(f,C,m)
        elapsed=time.perf_counter()-start+feature_s;t=time.perf_counter();pred=best[2].predict(T).tolist();infer=time.perf_counter()-t
        result[name]={'selection':{'C':best[1],'val_macro_f1':best[0]},'fit_seconds':elapsed,'test_prediction_seconds':infer,'test':metrics(yt,pred),'predictions':pred}
        joblib.dump({'vectorizer':vec,'classifier':best[2]},ROOT/'models'/f'{name}.joblib')
    save('results/baselines.json',result);print({k:v['test']['macro_f1'] for k,v in result.items()},flush=True)
if __name__=='__main__':run()
