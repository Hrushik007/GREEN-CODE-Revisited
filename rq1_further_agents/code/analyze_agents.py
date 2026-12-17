#!/usr/bin/env python3
import os as _gc_os
GC_ROOT = _gc_os.environ.get('GC_ROOT') or _gc_os.path.abspath(_gc_os.path.join(_gc_os.path.dirname(_gc_os.path.abspath(__file__)), '../..'))
import argparse, json, sys

import numpy as np
import torch

sys.path.insert(0, f'{GC_ROOT}/rq1_further_agents/code')
from replay_env import Pool

ap = argparse.ArgumentParser()
ap.add_argument('--pool', required=True)
ap.add_argument('--agents', nargs='+', required=True)
ap.add_argument('--T', type=float, nargs='+', default=[0.6, 0.9, 0.92])
ap.add_argument('--n', type=int, default=5000)
ap.add_argument('--out', required=True)
ap.add_argument('--obs_rmsnorm', default=None)
args = ap.parse_args()
torch.set_num_threads(8)
from stable_baselines3 import PPO

from replay_env import load_rmsnorm
pool = Pool(f'{GC_ROOT}/rq1_further_agents/data/{args.pool}', rmsnorm=load_rmsnorm(args.obs_rmsnorm) if args.obs_rmsnorm else None)
EX = pool.meta['layers'][1:]
NL = pool.meta['num_layers']
rng = np.random.default_rng(0)
recs = rng.choice(pool.valid, size=min(args.n, len(pool.valid)), replace=False)
recs.sort()
H = torch.tensor(pool.obs(np.stack([pool.hid[r][:, 1:] for r in recs]).astype(np.float32)))
P = np.stack([pool.preds[r] for r in recs])
lab = pool.labels[recs][:, :P.shape[1]]
n_st = pool.info[recs, 2]
mask = (np.arange(P.shape[1])[None] < n_st[:, None]) & (lab >= 0)
res = {}
for spec in args.agents:
    name, path = spec.split('=', 1)
    pol = PPO.load(path, device='cpu').policy
    with torch.no_grad():
        dist = pol.get_distribution(H.view(-1, H.shape[-1]))
        pe = dist.distribution.probs[:, 1].view(H.shape[:3]).numpy()
    r = dict(p_exit_mean=pe[mask].mean(0).tolist(), p_exit_std=pe[mask].std(0).tolist(),
             frac_first_exit=float((pe[..., 0][mask] > 0.5).mean()))
    for T in args.T:
        ok = (pe > 0.5) & (pe > T)
        first = np.where(ok.any(-1), ok.argmax(-1), -1)
        layer = np.where(first >= 0, np.array(EX)[np.clip(first, 0, None)], NL - 1)
        emitted = np.take_along_axis(P, layer[..., None], -1)[..., 0]
        m = mask
        hist = {int(k): int(v) for k, v in zip(*np.unique(layer[m], return_counts=True))}
        r[f'T{T}'] = dict(hist=hist, mean_layers=float(np.mean(np.minimum(layer[m] + 1, NL))),
                          acc_label=float((emitted[m] == lab[m]).mean()),
                          acc_final=float((emitted[m] == P[..., -1][m]).mean()))
    res[name] = r
    t9 = r.get('T0.9', {})
    print(f"{name:24s} first-exit>0.5 {r['frac_first_exit']:.3f}  std@3 {r['p_exit_std'][0]:.3f} "
          f"T0.9 layers {t9.get('mean_layers', 0):.1f} acc_label {t9.get('acc_label', 0):.3f} acc_final {t9.get('acc_final', 0):.3f}",
          flush=True)
res['_ref'] = dict(full_acc_label=float((P[..., -1][mask] == lab[mask]).mean()), n_tokens=int(mask.sum()))
json.dump(res, open(args.out, 'w'))
print('ANALYZE_DONE', args.out, res['_ref'])
