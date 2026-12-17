#!/usr/bin/env python3
import os as _gc_os
GC_ROOT = _gc_os.environ.get('GC_ROOT') or _gc_os.path.abspath(_gc_os.path.join(_gc_os.path.dirname(_gc_os.path.abspath(__file__)), '../..'))
import argparse, json, os, random, time

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument('--name', required=True)
ap.add_argument('--model', required=True)
ap.add_argument('--tokenizer', default=None)
ap.add_argument('--family', choices=['opt', 'llama', 'qwen'], default='opt')
ap.add_argument('--dataset', choices=['java', 'python'], default='java')
ap.add_argument('--n', type=int, default=40000)
ap.add_argument('--seed', type=int, default=7)
ap.add_argument('--exits', type=int, nargs='+', default=[3, 5, 7, 9, 11, 13, 15, 19, 23, 27])
ap.add_argument('--max_new', type=int, default=15)
ap.add_argument('--max_ctx', type=int, default=1024)
ap.add_argument('--events', default=None, help='npy info file of another pool: reuse its (sample, ctx) events')
ap.add_argument('--dtype', default='float32')
args = ap.parse_args()

import datasets
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT = f'{GC_ROOT}/rq1_further_agents/data/pool_{args.name}'
os.makedirs(OUT, exist_ok=True)
tok = AutoTokenizer.from_pretrained(args.tokenizer or args.model, use_fast=(args.family != 'opt'))
model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=getattr(torch, args.dtype)).cuda().eval()
cfg = model.config
NL, D = cfg.num_hidden_layers, cfg.hidden_size
EOS = tok.eos_token_id
LAYERS = [0] + list(args.exits)
if args.family == 'opt':
    norm, head = model.model.decoder.final_layer_norm, model.lm_head
else:
    norm, head = model.model.norm, model.lm_head

ds = datasets.load_dataset('google/code_x_glue_cc_code_completion_token', name=args.dataset, split='train')
codes = [' '.join(c[1:-1]) for c in ds['code']]

if args.events:
    ev = np.load(args.events)
    events = [(int(s), None, int(c)) for s, c in ev[:, :2]]
else:
    rng = random.Random(args.seed)
    events = [(rng.randint(0, len(codes) - 1), rng.uniform(0.2, 0.6), None) for _ in range(args.n)]
N, T = len(events), args.max_new
preds = np.lib.format.open_memmap(f'{OUT}/preds.npy', 'w+', np.int32, (N, T, NL))
hid = np.lib.format.open_memmap(f'{OUT}/hid.npy', 'w+', np.float16, (N, T, len(LAYERS), D))
labels = np.full((N, T + 1), -1, np.int64)
info = np.zeros((N, 5), np.int64)
frac = np.zeros(N, np.float64)
t0 = time.time()
with torch.no_grad():
    for i, (s, r, cfix) in enumerate(events):
        ids = tok(codes[s], return_tensors='pt')['input_ids'].cuda()
        ctx = cfix if cfix is not None else int(ids.size(1) * r)
        if ctx >= args.max_ctx:
            ctx = args.max_ctx
        info[i, [0, 1, 4]] = (s, ctx, ids.size(1)); frac[i] = r if r is not None else np.nan
        if ctx <= 0:
            continue
        x, past = ids[:, :ctx], None
        for t in range(T):
            o = model(input_ids=x, past_key_values=past, use_cache=True, output_hidden_states=True)
            past, hs = o.past_key_values, o.hidden_states
            h = torch.stack([hs[l + 1][0, -1] for l in range(NL - 1)])
            p = head(norm(h)).float().argmax(-1)
            fin = o.logits[0, -1].float()
            preds[i, t, :NL - 1] = p.cpu().numpy(); preds[i, t, NL - 1] = int(fin.argmax())
            hid[i, t] = torch.stack([hs[l + 1][0, -1] for l in LAYERS]).half().cpu().numpy()
            fin[EOS] = -float('inf')
            x = fin.argmax().view(1, 1)
        lab = ids[0, ctx:ctx + T + 1].cpu().numpy()
        labels[i, :len(lab)] = lab
        f = np.where(preds[i, :, NL - 1] == EOS)[0]
        info[i, 2:4] = (T, f[0] + 1 if len(f) else T)
        if i % 1000 == 0:
            el = time.time() - t0
            print(f'{i}/{N} {el / (i + 1):.3f}s/gen eta {(N - i) * el / (i + 1) / 3600:.2f}h', flush=True)
preds.flush(); hid.flush()
np.save(f'{OUT}/labels.npy', labels); np.save(f'{OUT}/info.npy', info); np.save(f'{OUT}/frac.npy', frac)
json.dump(dict(vars(args), layers=LAYERS, num_layers=NL, hidden=D, eos=EOS, n=N), open(f'{OUT}/meta.json', 'w'))
print('POOL_DONE', OUT, f'{time.time() - t0:.0f}s')
