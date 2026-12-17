#!/usr/bin/env python3
import os as _gc_os
GC_ROOT = _gc_os.environ.get('GC_ROOT') or _gc_os.path.abspath(_gc_os.path.join(_gc_os.path.dirname(_gc_os.path.abspath(__file__)), '../..'))
import json, os, sys

sys.path.insert(0, f'{GC_ROOT}/rq3_train_once'); sys.path.insert(0, f'{GC_ROOT}/rq4_kv_cache/code')
import torch
from transformers import AutoTokenizer
from common import ExitOPT, LITE_DIR, load_backbone
from harness import run_eval
from kvdecoder import KVExitOPT

OUT = f'{GC_ROOT}/rq1_further_agents/out/fp32_low_bits'; os.makedirs(OUT, exist_ok=True)
tok = AutoTokenizer.from_pretrained(LITE_DIR, use_fast=False)


def stats(m):
    z = n = sub = 0
    for p in m.parameters():
        b = p.detach().float().contiguous().view(torch.int32)
        z += int(((b & 0x1FFF) == 0).sum()); n += b.numel()
        sub += int(((p.abs() < torch.finfo(torch.float32).tiny) & (p != 0)).sum())
    return dict(low13_zero=z / n, subnormal=sub / n, n=n)


def round16(m):
    with torch.no_grad():
        for p in m.parameters():
            p.copy_(p.half().float())
    return m


def randbits(m, seed=0):
    g = torch.Generator(device='cuda').manual_seed(seed)
    with torch.no_grad():
        for p in m.parameters():
            b = p.view(torch.int32)
            r = torch.randint(0, 0x2000, b.shape, generator=g, device='cuda', dtype=torch.int32)
            nz = p != 0
            b.copy_(torch.where(nz, (b & ~0x1FFF) | r, b))
    return m


ws = json.load(open(f'{OUT}/weight_stats.json')) if os.path.exists(f'{OUT}/weight_stats.json') else {}
variants = [('base', 'base', None), ('lite', 'lite', None), ('lite_r16', 'lite', round16),
            ('anc', 'anchored:anchored_a5', None), ('anc_r16', 'anchored:anchored_a5', round16),
            ('base_rand', 'base', randbits)]
for name, bb, fn in variants:
    m = load_backbone(bb)
    if fn:
        m = fn(m)
    if name not in ws:
        ws[name] = stats(m); json.dump(ws, open(f'{OUT}/weight_stats.json', 'w'), indent=1)
        print(name, ws[name], flush=True)
    for dname, dec in (('nocache', ExitOPT(m)), ('kv', KVExitOPT(m))):
        path = f'{OUT}/{name}_{dname}.json'
        if not os.path.exists(path):
            r = run_eval(f'{name}_{dname}', dec, 'full', tok, 'java_xglue', path)
            print(f'  {name} {dname}: {r["metrics"]["total_energy"] / sum(r["n_new"]):.3f} J/token', flush=True)
    m = dec = None; import gc; gc.collect(); torch.cuda.empty_cache()
print('FP32_LOW_BITS_DONE')
