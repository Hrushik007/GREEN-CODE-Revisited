import os as _gc_os
GC_ROOT = _gc_os.environ.get('GC_ROOT') or _gc_os.path.abspath(_gc_os.path.join(_gc_os.path.dirname(_gc_os.path.abspath(__file__)), '..'))
import json, numpy as np, sys
from multiprocessing import Pool
from codebleu import calc_codebleu
G=f'{GC_ROOT}/rq3_train_once/out/gen/main/'
B=2000
full=json.load(open(G+'lite_full__java_xglue.json'))
cfgs={'0.5':'lite_gcT05','0.9':'lite_gc','0.95':'lite_gcT095','0.98':'lite_gcT098','0.99':'lite_gcT099','0.995':'lite_gcT0995','0.997':'lite_gcT0997','fix3':'lite_fix3'}
assert all(full['refs'][i]==json.load(open(G+'lite_gc__java_xglue.json'))['refs'][i] for i in range(1001))
idx=np.random.default_rng(0).integers(0,1001,size=(B,1001))
def cb(refs,preds): return calc_codebleu(refs,preds,lang='java',weights=(0.25,)*4,tokenizer=None)['codebleu']
def job(args):
    T,b=args; d=json.load(open(G+cfgs[T]+'__java_xglue.json')); ii=idx[b]
    r=[full['refs'][i] for i in ii]
    return T,b,cb(r,[d['preds'][i] for i in ii])-cb(r,[full['preds'][i] for i in ii])
if __name__=='__main__':
    out={}
    for T,c in cfgs.items():
        d=json.load(open(G+c+'__java_xglue.json'))
        a=np.array(d['metrics']['rougeL_per_sample']); f=np.array(full['metrics']['rougeL_per_sample'])
        dr=(a[idx]-f[idx]).mean(1)
        out[T]=dict(cb_point=cb(full['refs'],d['preds'])-cb(full['refs'],full['preds']),rl_point=float(a.mean()-f.mean()),
                    rl_ci=[float(np.percentile(dr,2.5)),float(np.percentile(dr,97.5))])
    with Pool(int(sys.argv[1])) as p:
        res=p.map(job,[(T,b) for T in cfgs for b in range(B)],chunksize=20)
    for T in cfgs:
        v=np.array([x for t,b,x in res if t==T]); out[T]['cb_ci']=[float(np.percentile(v,2.5)),float(np.percentile(v,97.5))]
        print(T,out[T],flush=True)
    json.dump(out,open('rq1_ci.json','w'),indent=1)
