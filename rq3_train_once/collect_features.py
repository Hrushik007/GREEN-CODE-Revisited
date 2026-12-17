#!/usr/bin/env python3
import argparse, os
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from common import (load_adapters, EXITS, EVAL_DOMAINS, LITE_DIR, ROOT, ExitAdapters, dist_stats, eval_items, load_backbone,
                    load_codes, load_ppo_policy, CTX_FRAC, MAX_NEW)

ap = argparse.ArgumentParser()
ap.add_argument('--config', required=True, help='lite | lens:<run>')
ap.add_argument('--sets', nargs='+', default=['ctrl_train', 'ctrl_calib'] + [f'test_{d}' for d in EVAL_DOMAINS])
ap.add_argument('--lowrank', default=None, help='path to lowrank head; decision stats from it')
args = ap.parse_args()

tok = AutoTokenizer.from_pretrained(LITE_DIR, use_fast=False)
if args.config == 'lite':
    model, ad, ppo = load_backbone('lite'), None, load_ppo_policy()
elif args.config.startswith('anchored:'):
    run = args.config.split(':')[1]
    model, ad, ppo = load_backbone(args.config), load_adapters(run), None
else:
    run = args.config.split(':')[1]
    model, ad, ppo = load_backbone('base'), load_adapters(run), None
dec = model.model.decoder
LR = None
if args.lowrank:
    from common import LowRankHead
    LR = LowRankHead(args.lowrank)
OUT = f'{ROOT}/out/features/{args.config.replace(":", "_")}' + ('_lr' if args.lowrank else ''); os.makedirs(OUT, exist_ok=True)


def items_for(set_name):
    if set_name.startswith('test_'):
        return eval_items(tok, set_name[5:], 1000)
    rows = load_codes('java_xglue', 'validation')
    rows = rows[:3000] if set_name == 'ctrl_train' else rows[3000:4000]
    rng = np.random.default_rng(0 if set_name == 'ctrl_train' else 1)
    out = []
    for c in rows:
        ids = tok(c)['input_ids'][:1024]
        ctx = int(len(ids) * rng.uniform(0.1, 0.6))
        if ctx > 0 and len(ids) > ctx:
            out.append((ids, ctx))
    return out


for s in args.sets:
    fn = f'{OUT}/{s}.npz'
    if os.path.exists(fn):
        print('exists', fn); continue
    rec = {k: [] for k in ['conf', 'margin', 'ent', 'top1', 'atop1', 'pprev', 'final_top1', 'label', 'sample', 'ppo_pexit']}
    for si, (ids, ctx) in enumerate(items_for(s)):
        end = min(len(ids), ctx + MAX_NEW)
        x = torch.tensor([ids[:end]], device='cuda')
        with torch.no_grad():
            hs = model(input_ids=x, output_hidden_states=True).hidden_states
            pos = torch.arange(ctx - 1, end - 1, device='cuda')
            final = model.lm_head(hs[32][0, pos]).argmax(-1)
            cs, ms, es, ts, ats, pps, pe = [], [], [], [], [], [], []
            prev_top = None
            for l in EXITS:
                raw = hs[l + 1][0, pos]
                h = raw if ad is None else ad(raw, l)
                xe = dec.final_layer_norm(h)
                logp = F.log_softmax(model.lm_head(xe).float(), -1)
                dlogp = logp if LR is None else F.log_softmax(LR(xe).float(), -1)
                c, m, e, t = dist_stats(dlogp)
                cs.append(c); ms.append(m); es.append(e); ats.append(t); ts.append(logp.argmax(-1))
                pps.append(torch.zeros_like(c) if prev_top is None else dlogp.gather(-1, prev_top[:, None])[:, 0].exp())
                prev_top = t
                if ppo is not None:
                    pe.append(F.softmax(ppo(raw.float()), -1)[:, 1])
            for k, v in [('conf', cs), ('margin', ms), ('ent', es), ('top1', ts), ('atop1', ats), ('pprev', pps)]:
                rec[k].append(torch.stack(v, 1).cpu().numpy())
            if ppo is not None:
                rec['ppo_pexit'].append(torch.stack(pe, 1).cpu().numpy())
            rec['final_top1'].append(final.cpu().numpy()); rec['label'].append(x[0, ctx:end].cpu().numpy())
            rec['sample'].append(np.full(len(pos), si))
    arrs = {k: np.concatenate(v) for k, v in rec.items() if v}
    np.savez_compressed(fn, **arrs)
    agree = (arrs['top1'] == arrs['final_top1'][:, None]).mean(0)
    print(f'[{args.config} | {s}] tokens={len(arrs["label"])} final_acc={(arrs["final_top1"] == arrs["label"]).mean():.3f} '
          f'agree@L3={agree[0]:.3f} @L13={agree[5]:.3f} @L27={agree[-1]:.3f}', flush=True)
