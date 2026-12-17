#!/usr/bin/env python3
import os as _gc_os
GC_ROOT = _gc_os.environ.get('GC_ROOT') or _gc_os.path.abspath(_gc_os.path.join(_gc_os.path.dirname(_gc_os.path.abspath(__file__)), '../..'))
import argparse, json, os, sys

sys.path.insert(0, f'{GC_ROOT}/rq3_train_once')
sys.path.insert(0, f'{GC_ROOT}/green_code_upstream')
sys.path.insert(0, f'{GC_ROOT}/rq1_further_agents/code')
ap = argparse.ArgumentParser()
ap.add_argument('--tag', required=True)
ap.add_argument('--agents', nargs='+', required=True, help='name=path/to/model.zip (or name=full / name=fixedL)')
ap.add_argument('--T', type=float, nargs='+', default=[0.6, 0.9, 0.92])
ap.add_argument('--domain', default='java_xglue')
ap.add_argument('--model', default='lite')
ap.add_argument('--n', type=int, default=1000)
ap.add_argument('--family', choices=['opt', 'llama'], default='opt')
ap.add_argument('--obs_rmsnorm', action='store_true', help='llama: agent observes final-RMSNorm(hidden)')
args = ap.parse_args()

import torch
from transformers import AutoTokenizer
import common
from common import BASE_ID, ExitOPT, load_backbone
from harness import run_eval

_orig_load = common.load_codes


def load_codes(domain, split='test'):
    if domain == 'py150_xglue':
        import datasets
        ds = datasets.load_dataset('google/code_x_glue_cc_code_completion_token', name='python', split=split)
        return [' '.join(c[1:-1]) for c in ds['code'][:5000]]
    return _orig_load(domain, split)


common.load_codes = load_codes
common.CODEBLEU_LANG['py150_xglue'] = 'python'


def eval_items(tok, domain, n=1000, split='test'):
    items = []
    for code in common.load_codes(domain, split)[: n + 1]:
        ids = tok(code)['input_ids']
        ctx = int(len(ids) * common.CTX_FRAC)
        if ctx > 2048 or (args.family == 'opt' and ctx + common.MAX_NEW > 2048):
            ctx = 2048 - 1 - common.MAX_NEW
        if ctx <= 0:
            continue
        items.append((ids, ctx))
    return items


import harness
harness.eval_items = eval_items

OUT = f'{GC_ROOT}/rq1_further_agents/out/gen/{args.tag}'
os.makedirs(OUT, exist_ok=True)
if args.family == 'llama':
    from transformers import AutoModelForCausalLM
    from exit_llama import ExitLlama
    tok = AutoTokenizer.from_pretrained(args.model)
    m = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32).cuda().eval()
    dec = ExitLlama(m)
    dec.obs_norm = args.obs_rmsnorm
else:
    own = args.model not in ('lite', 'base') and os.path.exists(os.path.join(args.model, 'vocab.json'))
    tok = AutoTokenizer.from_pretrained(args.model if own else BASE_ID, use_fast=False)
    m = load_backbone(args.model) if args.model in ('lite', 'base') else None
    if m is None:
        from transformers import OPTForCausalLM
        m = OPTForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32).cuda().eval()
    dec = ExitOPT(m)
for spec in args.agents:
    name, path = spec.split('=', 1)
    if path == 'full':
        jobs = [(f'{name}', 'full')]
    elif path.startswith('fixed'):
        jobs = [(f'{name}', ('fixed', int(path[5:])))]
    else:
        from stable_baselines3 import PPO
        from src.models.rl.enviornments.sb3_torch_wrapper import SB3TorchWrapper
        pol = SB3TorchWrapper(PPO.load(path, device='cuda'), device='cuda').eval()
        jobs = [(f'{name}_T{t}', ('ppo', pol, t)) for t in args.T]
    for nm, policy in jobs:
        out = f'{OUT}/{nm}__{args.domain}.json'
        if os.path.exists(out):
            print('skip', out); continue
        run_eval(nm, dec, policy, tok, args.domain, out, n=args.n)
print('EVAL_DONE', args.tag)
