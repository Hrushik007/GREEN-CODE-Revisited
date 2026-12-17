#!/usr/bin/env python3
import argparse, json, os
import torch
from transformers import AutoTokenizer
from common import (EVAL_DOMAINS, LITE_DIR, ROOT, ExitOPT, FeatureController, LowRankHead, PPOFeatController, load_adapters,
                    load_backbone, load_ppo_policy)
from harness import run_eval

LENS_RUN = os.environ.get('LENS_RUN', 'lens_java')
ANC_RUN = os.environ.get('ANC_RUN', 'anchored_a5')
ap = argparse.ArgumentParser()
ap.add_argument('--configs', nargs='+', required=True)
ap.add_argument('--domains', nargs='+', default=EVAL_DOMAINS)
ap.add_argument('--n', type=int, default=1000)
ap.add_argument('--tag', default='main')
args = ap.parse_args()
OUT = f'{ROOT}/out/gen/{args.tag}'; os.makedirs(OUT, exist_ok=True)
tok = AutoTokenizer.from_pretrained(LITE_DIR, use_fast=False)

BB = {'lite': ('lite', None, 'lite'), 'base': ('base', None, None), 'lens': ('base', LENS_RUN, f'lens_{LENS_RUN}'),
      'anc': (f'anchored:{ANC_RUN}', ANC_RUN, f'anchored_{ANC_RUN}')}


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
    if pol.startswith('tgt'):
        kind, c, _ = controller(feat_cfg, 0.9)
        return (kind, c, json.load(open(f'{ROOT}/sweep/theta_targets.json'))[str(int(pol[3:]) / 100)])
    if pol.startswith('fix'):
        return ('fixed', int(pol[3:]))
    if pol == 'ctrlmatch':
        kind, c, _ = controller(feat_cfg, 0.9)
        return (kind, c, json.load(open(f'{ROOT}/out/matched_theta_{ANC_RUN}.json'))['theta'])
    if pol.startswith('ctrl'):
        return controller(feat_cfg, int(pol[4:]) / 100)
    if pol == 'conf90':
        return ('conf', float(json.load(open(f'{ROOT}/out/offline_{feat_cfg}.json'))['conf_rule']['theta']['0.9']))
    if pol == 'ppofeat':
        return ('feature', PPOFeatController(f'ppofeat_full_{feat_cfg}_s0'), 0.9)
    raise ValueError(pol)


loaded = {}
for cfg in args.configs:
    todo = [d for d in args.domains if not os.path.exists(f'{OUT}/{cfg}__{d}.json')]
    if not todo:
        continue
    bbname, pol = cfg.split('_', 1)
    bb, adrun, feat_cfg = BB[bbname]
    if bb not in loaded:
        loaded.clear(); torch.cuda.empty_cache()
        loaded[bb] = load_backbone(bb)
    cheap = not (pol in ('full', 'gc') or pol.startswith(('gcT', 'fix')))
    lr = LowRankHead(f'{ROOT}/ckpt/lowrank_{feat_cfg}_r512.pt') if cheap else None
    model = ExitOPT(loaded[bb], adapters=load_adapters(adrun) if (adrun and pol != 'full') else None, lowrank=lr)
    p = policy(pol, feat_cfg + '_lr' if cheap else feat_cfg)
    if cheap:
        model.enable_graphs(None if p[0] == 'conf' else p[1])
    for d in todo:
        run_eval(cfg, model, p, tok, d, f'{OUT}/{cfg}__{d}.json', n=args.n)
print('MATRIX_DONE', flush=True)
