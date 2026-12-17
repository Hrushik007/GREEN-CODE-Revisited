#!/usr/bin/env python3
import os as _gc_os
GC_ROOT = _gc_os.environ.get('GC_ROOT') or _gc_os.path.abspath(_gc_os.path.join(_gc_os.path.dirname(_gc_os.path.abspath(__file__)), '../..'))
import argparse, json, os, sys, time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from replay_env import ENVS, Pool

ap = argparse.ArgumentParser()
ap.add_argument('--pool', required=True)
ap.add_argument('--env', choices=list(ENVS), default='rand')
ap.add_argument('--seed', type=int, default=0)
ap.add_argument('--steps', type=int, default=500_000)
ap.add_argument('--lr', type=float, default=5e-5)
ap.add_argument('--ent', type=float, default=0.0)
ap.add_argument('--num_layers', type=int, default=32)
ap.add_argument('--exits', type=int, nargs='+', default=[3, 5, 7, 9, 11, 13, 15, 19, 23, 27])
ap.add_argument('--name', required=True)
ap.add_argument('--obs_rmsnorm', default=None, help='Llama model dir: agent observes RMSNorm(hidden) as the authors\' Llama class')
ap.add_argument('--threads', type=int, default=4)
ap.add_argument('--reward', type=float, nargs=4, metavar=('ALPHA', 'BETA', 'GAMMA', 'EPS'), default=None,
                help='align env only: alpha beta gamma eps (default 1 1 1 0.1 = EnvHiddenState defaults)')
args = ap.parse_args()
torch.set_num_threads(args.threads)

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

OUT = f'{GC_ROOT}/rq1_further_agents/ckpt/agents/{args.name}'
os.makedirs(OUT, exist_ok=True)
from replay_env import load_rmsnorm
pool = Pool(f'{GC_ROOT}/rq1_further_agents/data/{args.pool}', rmsnorm=load_rmsnorm(args.obs_rmsnorm) if args.obs_rmsnorm else None)
kw = dict(zip(('alpha', 'beta', 'gamma', 'eps'), args.reward)) if args.reward else {}
env = ENVS[args.env](pool, num_layers=args.num_layers, allowed_exits=args.exits, seed=args.seed, **kw)


class Stats(BaseCallback):
    def __init__(self):
        super().__init__()
        self.rows, self.rew, self.t0 = [], [], time.time()

    def _on_step(self):
        self.rew.append(float(self.locals['rewards'][0]))
        if self.n_calls % 10000 == 0:
            self.model.save(f'{OUT}/model_step_{self.n_calls}')
        return True

    def _on_rollout_end(self):
        h = env.last_exit_hist
        hist = {int(k): int(v) for k, v in zip(*np.unique(h, return_counts=True))} if h else {}
        self.rows.append(dict(step=self.num_timesteps, mean_reward=float(np.mean(self.rew)), exits=hist,
                              t=time.time() - self.t0))
        env.last_exit_hist = []
        self.rew = []


def lin(v):
    return lambda p: p * v


model = PPO('MlpPolicy', env, verbose=0, learning_rate=lin(args.lr), seed=args.seed, n_steps=4096, batch_size=512,
            n_epochs=6, ent_coef=args.ent, device='cpu', policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64])))
cb = Stats()
model.learn(total_timesteps=args.steps, callback=cb)
model.save(f'{OUT}/final_model')
json.dump(dict(args=vars(args), rollouts=cb.rows, n_draws=len(env.draws), n_unique=len(set(env.draws))),
          open(f'{OUT}/train_stats.json', 'w'))
print('AGENT_DONE', args.name, f'{time.time() - cb.t0:.0f}s', 'draws', len(env.draws), 'unique', len(set(env.draws)))
