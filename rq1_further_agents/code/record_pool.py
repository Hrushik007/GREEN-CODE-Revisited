#!/usr/bin/env python3
import os as _gc_os
GC_ROOT = _gc_os.environ.get('GC_ROOT') or _gc_os.path.abspath(_gc_os.path.join(_gc_os.path.dirname(_gc_os.path.abspath(__file__)), '../..'))
import argparse, json, os, random, sys, time

import numpy as np
import torch

sys.path.insert(0, f'{GC_ROOT}/green_code_upstream')
ap = argparse.ArgumentParser()
ap.add_argument('--name', required=True)
ap.add_argument('--model', required=True)
ap.add_argument('--family', choices=['opt', 'llama'], default='opt')
ap.add_argument('--dataset', choices=['java', 'python'], default='java')
ap.add_argument('--n', type=int, default=40000)
ap.add_argument('--seed', type=int, default=7)
ap.add_argument('--exits', type=int, nargs='+', default=[3, 5, 7, 9, 11, 13, 15, 19, 23, 27])
ap.add_argument('--max_new', type=int, default=15)
ap.add_argument('--max_ctx', type=int, default=1024)
ap.add_argument('--events', default=None, help='json list of [sample, ctx_frac] to record instead of random draws')
args = ap.parse_args()

import datasets
from transformers import AutoTokenizer

OUT = f'{GC_ROOT}/rq1_further_agents/data/pool_{args.name}'
os.makedirs(OUT, exist_ok=True)
if args.family == 'opt':
    from src.models.opt.modeling_opt_ee_rl import OPTEESingleHeadRLHiddenState as M
    tok = AutoTokenizer.from_pretrained(args.model, use_fast=False)
else:
    from src.models.llama.modeling_llama_rl_ee import LlamaEESingleHeadRL as M
    tok = AutoTokenizer.from_pretrained(args.model)
model = M.from_pretrained(args.model, mode='train_rl_gen').to('cuda').eval()
NL = model.config.num_hidden_layers
D = model.config.hidden_size
EOS = tok.eos_token_id
LAYERS = [0] + list(args.exits)

ds = datasets.load_dataset('google/code_x_glue_cc_code_completion_token', name=args.dataset, split='train')
codes = [' '.join(c[1:-1]) for c in ds['code']]

if args.events:
    events = json.load(open(args.events))
else:
    rng = random.Random(args.seed)
    events = [(rng.randint(0, len(codes) - 1), rng.uniform(0.2, 0.6)) for _ in range(args.n)]
N, T = len(events), args.max_new
preds = np.lib.format.open_memmap(f'{OUT}/preds.npy', 'w+', np.int32, (N, T, NL))
hid = np.lib.format.open_memmap(f'{OUT}/hid.npy', 'w+', np.float16, (N, T, len(LAYERS), D))
labels = np.full((N, T + 1), -1, np.int64)
info = np.zeros((N, 4), np.int64)
t0 = time.time()
with torch.no_grad():
    for i, (s, r) in enumerate(events):
        enc = tok(codes[s], return_tensors='pt').to('cuda')
        ids, am = enc['input_ids'], enc['attention_mask']
        ctx = int(ids.size(1) * r)
        if ctx >= args.max_ctx:
            ctx = args.max_ctx
        info[i, :2] = (s, ctx)
        if ctx <= 0:
            continue
        model.generate(ids[:, :ctx], attention_mask=am[:, :ctx], max_new_tokens=T, min_new_tokens=T,
                       do_sample=False, num_beams=1)
        st = model.get_states(); model.reset_states()
        n = min(len(st), T)
        for t in range(n):
            preds[i, t] = torch.cat([st[t][l]['prediction'] for l in range(NL)]).cpu().numpy()
            hid[i, t] = torch.stack([st[t][l]['hidden_state'][0, -1] for l in LAYERS]).half().cpu().numpy()
        lab = ids[0, ctx:ctx + T + 1].cpu().numpy()
        labels[i, :len(lab)] = lab
        fin = np.where(preds[i, :n, NL - 1] == EOS)[0]
        info[i, 2:] = (n, fin[0] + 1 if len(fin) else n)
        if i % 500 == 0:
            el = time.time() - t0
            print(f'{i}/{N} {el / (i + 1):.3f}s/gen eta {(N - i) * el / (i + 1) / 3600:.2f}h', flush=True)
preds.flush(); hid.flush()
np.save(f'{OUT}/labels.npy', labels); np.save(f'{OUT}/info.npy', info)
json.dump(dict(vars(args), layers=LAYERS, num_layers=NL, hidden=D, eos=EOS, n=N), open(f'{OUT}/meta.json', 'w'))
print('POOL_DONE', OUT, f'{time.time() - t0:.0f}s')
