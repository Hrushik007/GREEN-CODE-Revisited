#!/usr/bin/env python3
import json, os, sys
import numpy as np
import torch
from common import EXITS, EVAL_DOMAINS, ROOT, FeatureController
from offline_lib import load, sequential, stats

CONFIGS = sys.argv[1:] or ['lite', 'lens_lens_java']
SWEEP = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98]
torch.set_grad_enabled(False)


def ctrl_score(cfg, seed):
    ck = torch.load(f'{ROOT}/ckpt/controller_{cfg}_s{seed}.pt', map_location='cpu')
    c = FeatureController(); c.load_state_dict(ck['state']); c.eval()
    return (lambda z: c.prob(torch.tensor(z['X'])).numpy()), {float(k): v for k, v in ck['theta'].items()}


def ppofeat_score(cfg, variant):
    name = f'ppofeat_{variant}_{cfg}_s0'
    if not os.path.exists(f'{ROOT}/ckpt/{name}.zip'):
        return None
    from stable_baselines3 import PPO
    pol = PPO.load(f'{ROOT}/ckpt/{name}', device='cpu').policy
    nz = np.load(f'{ROOT}/ckpt/{name}_norm.npz')

    def f(z):
        x = torch.tensor((z['X'] - nz['mu']) / nz['sd'], dtype=torch.float32)
        p = torch.softmax(pol.action_net(pol.mlp_extractor.policy_net(x)), -1)[..., 1].numpy()
        return np.where(p > 0.5, p, 0)
    return f


R = json.load(open(f'{ROOT}/out/offline_all.json')) if os.path.exists(f'{ROOT}/out/offline_all.json') else {}
for cfg in CONFIGS:
    tests = {d: load(cfg, f'test_{d}') for d in EVAL_DOMAINS}
    off = json.load(open(f'{ROOT}/out/offline_{cfg}.json'))
    r = {'domains': {}}
    scorers = {f'ctrl_s{s}': ctrl_score(cfg, s) for s in (0, 1, 2)}
    for d, z in tests.items():
        dd = {'full': stats(z, np.full(len(z['label']), len(EXITS))),
              'oracle': stats(z, sequential(z['agree'].astype(float), 0.5)),
              'fixed': {l: stats(z, np.full(len(z['label']), i)) for i, l in enumerate(EXITS)},
              'conf_sweep': {t: stats(z, sequential(z['conf'], t)) for t in SWEEP},
              'conf_javacal': {t: stats(z, sequential(z['conf'], th)) for t, th in off['conf_rule']['theta'].items()}}
        for k, (f, th) in scorers.items():
            sc = f(z)
            dd[f'{k}_sweep'] = {t: stats(z, sequential(sc, t)) for t in SWEEP}
            dd[f'{k}_javacal'] = {t: stats(z, sequential(sc, h)) for t, h in th.items()}
        for v in ('input', 'full'):
            f = ppofeat_score(cfg, v)
            if f is not None:
                sc = f(z)
                dd[f'ppofeat_{v}'] = {T: stats(z, sequential(sc, T)) for T in [0.5, 0.6, 0.8, 0.9, 0.92]}
        if 'ppo_pexit' in z:
            pe = np.where(z['ppo_pexit'] > 0.5, z['ppo_pexit'], 0)
            dd['gc_ppo'] = {T: stats(z, sequential(pe, T)) for T in [0.6, 0.8, 0.9, 0.92]}
        r['domains'][d] = dd
    R[cfg] = r
    print(f'\n=== {cfg}: token acc / compute saving (Java-calibrated, target agreement 0.90) ===')
    for d in EVAL_DOMAINS:
        dd = r['domains'][d]
        c = [dd[f'ctrl_s{s}_javacal'][0.9] for s in (0, 1, 2)]
        line = (f'{d:15s} full {dd["full"]["acc"]:.3f} | ctrl {np.mean([x["acc"] for x in c]):.3f}/{np.mean([x["compute_saving"] for x in c]):.2f}'
                f' agr {np.mean([x["agree"] for x in c]):.3f} | conf {dd["conf_javacal"]["0.9"]["acc"]:.3f}/{dd["conf_javacal"]["0.9"]["compute_saving"]:.2f}')
        for v in ('input', 'full'):
            if f'ppofeat_{v}' in dd:
                p = dd[f'ppofeat_{v}'][0.9]
                line += f' | ppo-{v} {p["acc"]:.3f}/{p["compute_saving"]:.2f} L3 {p["frac_L3"]:.2f}'
        if 'gc_ppo' in dd:
            p = dd['gc_ppo'][0.9]; line += f' | GC {p["acc"]:.3f}/{p["compute_saving"]:.2f}'
        line += f' | oracle save {dd["oracle"]["compute_saving"]:.2f}'
        print(line)
json.dump(R, open(f'{ROOT}/out/offline_all.json', 'w'))
