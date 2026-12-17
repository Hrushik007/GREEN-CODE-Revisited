#!/usr/bin/env python3
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from common import EXITS, LITE_DIR, ROOT, eval_items, load_adapters, load_backbone, load_codes

ap = argparse.ArgumentParser()
ap.add_argument('--backbone', default='anchored:anchored_a5')
ap.add_argument('--adapters', default='anchored_a5')
ap.add_argument('--name', default='anchored_anchored_a5')
ap.add_argument('--ranks', type=int, nargs='+', default=[128, 256, 512])
args = ap.parse_args()
tok = AutoTokenizer.from_pretrained(LITE_DIR, use_fast=False)
m = load_backbone(args.backbone); dec = m.model.decoder
ad = load_adapters(args.adapters) if args.adapters != 'none' else None
W = m.lm_head.weight.float()


@torch.no_grad()
def states(items, cap=4000):
    xs = []
    for ids, ctx in items:
        end = min(len(ids), ctx + 15)
        hs = m(input_ids=torch.tensor([ids[:end]], device='cuda'), output_hidden_states=True).hidden_states
        for l in EXITS:
            h = hs[l + 1][0, ctx - 1:end - 1]
            xs.append(dec.final_layer_norm(h if ad is None else ad(h, l)).float())
        if sum(len(x) for x in xs) > cap * len(EXITS):
            break
    return torch.cat(xs)


rows = load_codes('java_xglue', 'validation')[:3000]
rng = np.random.default_rng(0)
java_items = []
for c in rows[:600]:
    ids = tok(c)['input_ids'][:1024]; ctx = int(len(ids) * rng.uniform(0.1, 0.6))
    if 0 < ctx < len(ids):
        java_items.append((ids, ctx))
Xj = states(java_items, 6000)
Xjs = states(eval_items(tok, 'javascript_csn', 300), 3000)
C = (Xj.T @ Xj) / len(Xj)
evals, evecs = torch.linalg.eigh(C)
order = torch.argsort(evals, descending=True); evecs = evecs[:, order]
for r in args.ranks:
    Q = evecs[:, :r].T.contiguous()
    P = (W @ Q.T).contiguous()
    out = {}
    for nm, X in [('java', Xj), ('js', Xjs)]:
        idx = torch.randperm(len(X), device='cuda')[:8000]
        x = X[idx]
        full = F.log_softmax(x @ W.T, -1); appr = F.log_softmax((x @ Q.T).half() @ P.half().T, -1).float()
        cf, ca = full.max(-1).values.exp(), appr.max(-1).values.exp()
        out[nm] = dict(top1_agree=float((full.argmax(-1) == appr.argmax(-1)).float().mean()),
                       conf_corr=float(torch.corrcoef(torch.stack([cf, ca]))[0, 1]))
    print(f'rank {r}: ' + ' | '.join(f"{k}: top1 agree {v['top1_agree']:.3f}, conf corr {v['conf_corr']:.3f}" for k, v in out.items()), flush=True)
    torch.save({'P': P.half().cpu(), 'Q': Q.half().cpu(), 'rank': r, 'quality': out}, f'{ROOT}/ckpt/lowrank_{args.name}_r{r}.pt')
