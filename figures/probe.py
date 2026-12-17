import os as _gc_os
GC_ROOT = _gc_os.environ.get('GC_ROOT') or _gc_os.path.abspath(_gc_os.path.join(_gc_os.path.dirname(_gc_os.path.abspath(__file__)), '..'))
import numpy as np, json, sys
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
D=f'{GC_ROOT}/rq1_rq2_diagnostics/out'
res={}
for dom in ['java_xglue','java_csn','javascript_csn','go_csn']:
    hd=np.load(f'{D}/hidden_opt-java_{dom}.npz'); tf=np.load(f'{D}/tf_opt-java_{dom}.npz')
    H=hd['h'].astype(np.float32); meta=hd['meta']
    key={(s,o):i for i,(s,o) in enumerate(zip(tf['sample'],tf['offset']))}
    idx=np.array([key[(s,o)] for s,o in meta])
    corr=tf['correct'][idx]; pex=tf['p_exit'][idx]; conf=tf['conf'][idx]
    groups=meta[:,0]; layers=list(tf['layers'][:10])
    out=[]
    for j,l in enumerate(layers):
        y=corr[:,j].astype(int)
        if y.min()==y.max(): out.append(None); continue
        pr=np.zeros(len(y))
        for tr,te in GroupKFold(5).split(H[:,j],y,groups):
            m=make_pipeline(StandardScaler(),LogisticRegression(C=0.01,max_iter=2000))
            m.fit(H[tr,j],y[tr]); pr[te]=m.predict_proba(H[te,j])[:,1]
        out.append(dict(layer=int(l),pos=float(y.mean()),probe=roc_auc_score(y,pr),
                        agent=roc_auc_score(y,pex[:,j]),conf=roc_auc_score(y,conf[:,j])))
        print(dom,out[-1],flush=True)
    res[dom]=out
json.dump(res,open('probe_results.json','w'),indent=1)
