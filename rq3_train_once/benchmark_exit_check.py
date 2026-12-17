import time

import torch
from transformers import AutoTokenizer

from common import LITE_DIR, ExitOPT, FeatureController, LowRankHead, eval_items, load_adapters, load_backbone

torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained(LITE_DIR, use_fast=False)
m = load_backbone('anchored:anchored_a5')
ad = load_adapters('anchored_a5')
ck = torch.load('ckpt/controller_anchored_anchored_a5_s0.pt')
c = FeatureController().cuda()
c.load_state_dict(ck['state'])
c.eval()
lr = LowRankHead('ckpt/lowrank_anchored_anchored_a5_r512.pt')
x = torch.randint(10, 50000, (1, 40), device='cuda')


def bench(eo, pol, n=100):
    for _ in range(10):
        eo.step(x, pol)
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(n):
        eo.step(x, pol)
    torch.cuda.synchronize()
    return (time.time() - t) / n * 1e3


never = ('feature', c, 1.01)
full = bench(ExitOPT(m, ad), 'full')
print(f'decoder layer, 40-token prefix without cache: {full / 32:.2f} ms (32 layers: {full:.2f} ms)')
for name, head in [('full LM head', None), ('rank-512 head', lr)]:
    t = bench(ExitOPT(m, ad, lowrank=head), never)
    print(f'exit check with the {name}: {(t - full) / 10:.2f} ms')
g = ExitOPT(m, ad, lowrank=lr)
g.enable_graphs(c)
eager = ExitOPT(m, ad, lowrank=lr)
pol = ('feature', c, 0.6)
items = eval_items(tok, 'javascript_csn', 30)
a = [eager.generate(ids[:ctx], pol) for ids, ctx in items]
b = [g.generate(ids[:ctx], pol) for ids, ctx in items]
print(f'CUDA graphs vs eager: identical outputs {sum(u == v for u, v in zip(a, b))}/{len(items)}, identical exits {eager.exit_log == g.exit_log}')
t = bench(g, never)
print(f'exit check with the rank-512 head in one CUDA graph: {(t - full) / 10:.2f} ms')
