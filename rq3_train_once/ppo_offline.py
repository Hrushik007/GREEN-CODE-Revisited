#!/usr/bin/env python3
import argparse, json
import numpy as np
import gymnasium as gym
from gymnasium import spaces
import torch
from stable_baselines3 import PPO
from common import EXITS, N_LAYERS, ROOT, features_offline

ap = argparse.ArgumentParser()
ap.add_argument('--config', required=True)
ap.add_argument('--variant', choices=['input', 'full'], required=True)
ap.add_argument('--steps', type=int, default=500_000)
ap.add_argument('--seed', type=int, default=0)
args = ap.parse_args()

z = dict(np.load(f'{ROOT}/out/features/{args.config}/ctrl_train.npz'))
X = features_offline(z['conf'], z['margin'], z['ent'], z.get('atop1', z['top1']), z['pprev'])
mu, sd = X.reshape(-1, 8).mean(0), X.reshape(-1, 8).std(0) + 1e-6
Xn = ((X - mu) / sd).astype(np.float32)
if args.variant == 'full':
    target = z['final_top1']
    hit = z['top1'] == target[:, None]
    opt = np.where(hit.any(1), np.array(EXITS)[hit.argmax(1)], N_LAYERS - 1)
    feasible = np.ones(len(target), bool)
else:
    target = z['label']
    hit = z['top1'] == target[:, None]
    fin = z['final_top1'] == target
    opt = np.where(hit.any(1), np.array(EXITS)[hit.argmax(1)], np.where(fin, N_LAYERS - 1, -1))
    feasible = opt > 0
tokens = np.where(feasible)[0]
samples = z['sample'][tokens]
starts = np.r_[0, np.where(np.diff(samples) != 0)[0] + 1]
episodes = [tokens[s:e] for s, e in zip(starts, np.r_[starts[1:], len(tokens)])]
LAST = EXITS[-1]


def next_exit(l):
    for e in EXITS:
        if e > l:
            return e
    return N_LAYERS - 1


def is_best_exit(o, l):
    if o not in EXITS:
        for e in EXITS:
            if e > o:
                return l == e
        return False
    return l == o


def reward(tk, j, action):
    l, o = EXITS[j], opt[tk]
    correct = z['top1'][tk, j] == target[tk]
    if action == 1:
        if correct and is_best_exit(o, l):
            r = 1.0
        elif correct:
            r = -(l - o)
        else:
            r = -(o - l) if l < o else -1.0
    else:
        if l < o:
            r = 1.0
        elif l == LAST:
            r = -LAST
        else:
            r = -(next_exit(l) - o)
    return r if r >= 0 else (r + LAST) / LAST - 1


class Env(gym.Env):
    def __init__(self):
        self.observation_space = spaces.Box(-np.inf, np.inf, (8,), np.float32)
        self.action_space = spaces.Discrete(2)
        self.rng = np.random.default_rng(args.seed)

    def reset(self, seed=None, options=None):
        self.ep = episodes[self.rng.integers(len(episodes))]; self.t = 0; self.j = 0; self.steps = 0
        return Xn[self.ep[0], 0], {}

    def step(self, a):
        tk = self.ep[self.t]
        r = reward(tk, self.j, int(a))
        if a == 1 or self.j == len(EXITS) - 1:
            self.t += 1; self.j = 0; self.steps += 1
        else:
            self.j += 1
        done = self.t >= len(self.ep) or self.steps > 14
        obs = Xn[self.ep[min(self.t, len(self.ep) - 1)], self.j]
        return obs, float(r), done, False, {}


def lin(v):
    return lambda p: p * v


model = PPO('MlpPolicy', Env(), learning_rate=lin(5e-5), n_steps=4096, batch_size=512, n_epochs=6, seed=args.seed,
            policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64])), verbose=0, device='cpu')
model.learn(total_timesteps=args.steps)
name = f'ppofeat_{args.variant}_{args.config}_s{args.seed}'
model.save(f'{ROOT}/ckpt/{name}')
np.savez(f'{ROOT}/ckpt/{name}_norm.npz', mu=mu, sd=sd)
with torch.no_grad():
    obs = torch.tensor(Xn.reshape(-1, 8))
    pe = torch.softmax(model.policy.action_net(model.policy.mlp_extractor.policy_net(obs)), -1)[:, 1].numpy()
pe = pe.reshape(-1, len(EXITS))
print(name, 'feasible tokens', len(tokens), '| mean P(exit) per exit:', np.round(pe.mean(0), 2).tolist(), flush=True)
