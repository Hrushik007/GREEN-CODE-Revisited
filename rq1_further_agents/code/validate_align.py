#!/usr/bin/env python3
import os as _gc_os
GC_ROOT = _gc_os.environ.get('GC_ROOT') or _gc_os.path.abspath(_gc_os.path.join(_gc_os.path.dirname(_gc_os.path.abspath(__file__)), '../..'))
import argparse, importlib, logging, sys, types

import numpy as np
import torch

AGENTS_ROOT = f'{GC_ROOT}/rq1_further_agents'
ap = argparse.ArgumentParser()
ap.add_argument('pool')
ap.add_argument('--episodes', type=int, default=3000)
ap.add_argument('--num_layers', type=int, default=32)
ap.add_argument('--exits', type=int, nargs='+', default=[3, 5, 7, 9, 11, 13, 15, 19, 23, 27])
ap.add_argument('--alpha', type=float, default=1.0)
ap.add_argument('--beta', type=float, default=1.0)
ap.add_argument('--gamma', type=float, default=1.0)
ap.add_argument('--eps', type=float, default=0.1)
args = ap.parse_args()

sys.path.insert(0, f'{AGENTS_ROOT}/code')
sys.path.insert(0, f'{GC_ROOT}/green_code_upstream')
mod = importlib.import_module('src.models.rl.enviornments.env_rand_alignment')
mod.logger = logging.getLogger('null'); mod.logger.disabled = True
mod.print = lambda *a, **k: None
Env = mod.EnvHiddenState
from replay_env import AlignReplay, Pool

pool = Pool(f'{AGENTS_ROOT}/data/{args.pool}')
L = args.num_layers
rep = AlignReplay(pool, num_layers=L, allowed_exits=args.exits, seed=1, alpha=args.alpha, beta=args.beta,
                  gamma=args.gamma, eps=args.eps)
up = object.__new__(Env)
up.num_layers, up.allowed_exits, up.DEBUG = L, list(args.exits), False
up.alpha, up.beta, up.gamma, up.eps = args.alpha, args.beta, args.gamma, args.eps
up.eps_exits, up.opt_exits, up.last_exit_pos = [], [], []
lay_t = {l: torch.tensor(l, dtype=torch.float32) / (L - 1) for l in range(L)}


def states_of(rec):
    out = []
    for t in range(rec.n):
        row = []
        for l in range(L):
            h = pool.hid[rec.r, t, pool.layer_pos[l]] if l in pool.layer_pos else np.zeros(pool.meta['hidden'])
            row.append(dict(prediction=int(rec.pred[t, l]), state=[None, lay_t[l]],
                            hidden_state=torch.from_numpy(np.asarray(h, np.float32)).view(1, 1, -1)))
        out.append(row)
    return out


rng = np.random.default_rng(0)
n = mr = md = 0; maxdiff = 0.0; rewards = []
for ep in range(args.episodes):
    o1, _ = rep.reset()
    up.model_states = states_of(rep.rec); up.llm_states_curr_tk = up.model_states[0]
    up.states_length = len(up.model_states); up.current_step = 0; up.current_token = 0; up.done = False
    up.layer_state = up.allowed_exits[0]; up.allowed_exits_idx = 0; up.last_episode_reward = 0; up.last_episode_steps = 0
    o2 = up.model_states[0][up.layer_state]['hidden_state'][0, -1, :].numpy()
    maxdiff = max(maxdiff, float(np.abs(o1 - o2).max()))
    p_exit = rng.uniform(0.2, 0.8)
    while True:
        a = int(rng.random() < p_exit)
        o1, r1, d1, _, _ = rep.step(a)
        o2, r2, d2, _, _ = up.step(a)
        r2 = float(r2); n += 1; rewards.append(r1)
        mr += abs(r1 - r2) > 1e-5; md += d1 != d2
        if o2 is not None and not d1:
            maxdiff = max(maxdiff, float(np.abs(o1 - o2).max()))
        if d1 or d2:
            break
rw = np.array(rewards)
print('ALIGN_VALIDATION', dict(pool=args.pool, episodes=args.episodes, steps=n, reward_mismatch=int(mr),
                               done_mismatch=int(md), obs_max_abs_diff=maxdiff,
                               reward_mean=float(rw.mean()), reward_pos_values=sorted(set(np.round(rw[rw > 0], 4)))[:5]))
