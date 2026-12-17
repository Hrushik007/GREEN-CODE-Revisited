#!/usr/bin/env python3
import os as _gc_os
GC_ROOT = _gc_os.environ.get('GC_ROOT') or _gc_os.path.abspath(_gc_os.path.join(_gc_os.path.dirname(_gc_os.path.abspath(__file__)), '../..'))
import argparse, gc, json, os, sys
sys.path.insert(0, f'{GC_ROOT}/rq3_train_once'); sys.path.insert(0, f'{GC_ROOT}/rq4_kv_cache/code')
import torch
from transformers import AutoTokenizer, OPTForCausalLM
from common import (EVAL_DOMAINS, LITE_DIR, ROOT, FeatureController, LowRankHead, load_adapters, load_backbone,
                    load_ppo_policy)
from harness import run_eval
from kvdecoder import HFGen, KVExitOPT
from kvdecoder_async import KVExitOPTLagged

KV_ROOT = f'{GC_ROOT}/rq4_kv_cache'
ANC_RUN = 'anchored_a5'
ap = argparse.ArgumentParser()
ap.add_argument('--configs', nargs='+', required=True)
ap.add_argument('--domains', nargs='+', default=EVAL_DOMAINS)
ap.add_argument('--n', type=int, default=1000)
ap.add_argument('--tag', default='kv')
args = ap.parse_args()
OUT = f'{KV_ROOT}/out/gen/{args.tag}'; os.makedirs(OUT, exist_ok=True)
tok = AutoTokenizer.from_pretrained(LITE_DIR, use_fast=False)
BB = {'lite': ('lite', None, 'lite'), 'base': ('base', None, None), 'anc': (f'anchored:{ANC_RUN}', ANC_RUN, f'anchored_{ANC_RUN}')}
HF = {'base8': ('facebook/opt-2.7b', 32), 'opt13': ('facebook/opt-1.3b', 24),
      'opt350': ('facebook/opt-350m', 24)}


def controller(feat_cfg, target, seed=0):
    ck = torch.load(f'{ROOT}/ckpt/controller_{feat_cfg}_s{seed}.pt', map_location='cuda')
    c = FeatureController().cuda(); c.load_state_dict(ck['state']); c.eval()
    return ('feature', c, {float(k): v for k, v in ck['theta'].items()}[target])


def policy(pol, feat_cfg):
    if pol == 'full':
        return 'full'
    if pol == 'gc':
        return ('ppo', load_ppo_policy(), 0.9)
    if pol.startswith('gcT'):
        return ('ppo', load_ppo_policy(), float('0.' + pol[4:]) if pol[3] == '0' else float(pol[3:]))
    if pol.startswith('fix'):
        return ('fixed', int(pol[3:]))
    if pol.startswith('tgt'):
        kind, c, _ = controller(feat_cfg, 0.9)
        f = f'{ROOT}/sweep/theta_targets.json' if feat_cfg.startswith('anchored') else f'{KV_ROOT}/out/theta_targets_{feat_cfg}.json'
        return (kind, c, json.load(open(f))[str(int(pol[3:]) / 100)])
    if pol == 'ctrlmatch':
        kind, c, _ = controller(feat_cfg, 0.9)
        return (kind, c, json.load(open(f'{ROOT}/out/matched_theta_{ANC_RUN}.json'))['theta'])
    if pol.startswith('ctrl'):
        t, s = (pol[4:].split('s') + ['0'])[:2]
        return controller(feat_cfg, int(t) / 100, int(s))
    if pol == 'conf90':
        return ('conf', float(json.load(open(f'{ROOT}/out/offline_{feat_cfg}.json'))['conf_rule']['theta']['0.9']))
    raise ValueError(pol)


def load_hf(bbname):
    mid, n = HF[bbname]
    if bbname == 'base16':
        m = OPTForCausalLM.from_pretrained(mid, torch_dtype=torch.float16).cuda()
    elif bbname == 'base8':
        from transformers import BitsAndBytesConfig
        m = OPTForCausalLM.from_pretrained(mid, quantization_config=BitsAndBytesConfig(load_in_8bit=True), device_map={'': 0})
    else:
        m = OPTForCausalLM.from_pretrained(mid, torch_dtype=torch.float32).cuda()
    return HFGen(m.eval(), n)


loaded, model = {}, None
for cfg in args.configs:
    todo = [d for d in args.domains if not os.path.exists(f'{OUT}/{cfg}__{d}.json')]
    if not todo:
        continue
    bbname, pol = cfg.split('_', 1)
    lag = pol.endswith('a') and pol.startswith(('ctrl', 'tgt'))
    pol = pol[:-1] if lag else pol
    if bbname in HF:
        assert pol == 'full', cfg
        model = None; loaded.clear(); gc.collect(); torch.cuda.empty_cache()
        model, p = load_hf(bbname), 'full'
    else:
        half = bbname.endswith('16')
        bb, adrun, feat_cfg = BB[bbname[:-2] if half else bbname]
        if bb not in loaded:
            model = None; loaded.clear(); gc.collect(); torch.cuda.empty_cache()
            loaded[bb] = load_backbone(bb, torch.float16 if half else torch.float32)
        cheap = not (pol in ('full', 'gc') or pol.startswith(('gcT', 'fix')))
        lr = LowRankHead(f'{ROOT}/ckpt/lowrank_{feat_cfg}_r512.pt') if cheap else None
        model = (KVExitOPTLagged if lag else KVExitOPT)(loaded[bb], adapters=load_adapters(adrun) if (adrun and pol != 'full') else None, lowrank=lr)
        p = policy(pol, feat_cfg + '_lr' if cheap else feat_cfg)
        if cheap:
            model.enable_graphs(None if p[0] == 'conf' else p[1])
    for d in todo:
        run_eval(cfg, model, p, tok, d, f'{OUT}/{cfg}__{d}.json', n=args.n)
    model = p = None; gc.collect(); torch.cuda.empty_cache()
print('MATRIX_DONE', flush=True)
