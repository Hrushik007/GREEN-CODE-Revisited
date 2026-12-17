import os as _gc_os
GC_ROOT = _gc_os.environ.get('GC_ROOT') or _gc_os.path.abspath(_gc_os.path.join(_gc_os.path.dirname(_gc_os.path.abspath(__file__)), '..'))
import numpy as np, json
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
D=f'{GC_ROOT}/rq1_rq2_diagnostics/out'
def load(dom):
    hd=np.load(f'{D}/hidden_opt-java_{dom}.npz'); tf=np.load(f'{D}/tf_opt-java_{dom}.npz')
    key={(s,o):i for i,(s,o) in enumerate(zip(tf['sample'],tf['offset']))}
    idx=np.array([key[(s,o)] for s,o in hd['meta']])
    return hd['h'].astype(np.float32), tf['correct'][idx], list(tf['layers'][:10])
Hs,Ys,L=load('java_xglue')
res={}
for dom in ['java_csn','javascript_csn','go_csn']:
    Ht,Yt,_=load(dom); r=[]
    for j in range(10):
        m=make_pipeline(StandardScaler(),LogisticRegression(C=0.01,max_iter=2000)).fit(Hs[:,j],Ys[:,j])
        r.append(roc_auc_score(Yt[:,j],m.predict_proba(Ht[:,j])[:,1]))
    res[dom]=r; print(dom,np.round(r,3))
json.dump(res,open('probe_transfer.json','w'))
