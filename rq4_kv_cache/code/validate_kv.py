import os as _gc_os
GC_ROOT = _gc_os.environ.get('GC_ROOT') or _gc_os.path.abspath(_gc_os.path.join(_gc_os.path.dirname(_gc_os.path.abspath(__file__)), '../..'))
import sys, time, torch
sys.path.insert(0, f'{GC_ROOT}/rq3_train_once'); sys.path.insert(0, f'{GC_ROOT}/rq4_kv_cache/code')
from transformers import AutoTokenizer
from common import LITE_DIR, ExitOPT, eval_items, load_backbone
from kvdecoder import KVExitOPT, HFGen
tok = AutoTokenizer.from_pretrained(LITE_DIR, use_fast=False)
m = load_backbone('lite')
items = eval_items(tok, 'java_xglue', 40)[:40]
nokv, kv, hf = ExitOPT(m), KVExitOPT(m), HFGen(m, 32)
def run(dec, pol):
    outs = []; torch.cuda.synchronize(); t = time.time()
    for ids, ctx in items: outs.append(dec.generate(ids[:ctx], pol)[0])
    torch.cuda.synchronize(); return outs, (time.time() - t) / len(items)
a, ta = run(nokv, 'full'); b, tb = run(kv, 'full'); c, tc = run(hf, 'full')
same = lambda x, y: sum(p == q for p, q in zip(x, y)) / len(x)
tokagree = lambda x, y: sum(sum(i == j for i, j in zip(p, q)) for p, q in zip(x, y)) / sum(max(len(p), len(q)) for p, q in zip(x, y))
print(f'full: nokv {ta:.3f}s kv {tb:.3f}s hf {tc:.3f}s | seq-identical kv=nokv {same(a,b):.3f} kv=hf {same(b,c):.3f} | tok kv/nokv {tokagree(a,b):.3f}')
for L in [7, 15, 23]:
    x, _ = run(nokv, ('fixed', L)); y, _ = run(kv, ('fixed', L))
    print(f'fixed {L}: tok agreement kv vs nokv {tokagree(x, y):.3f}')
