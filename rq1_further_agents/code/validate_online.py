#!/usr/bin/env python3
import os as _gc_os
GC_ROOT = _gc_os.environ.get('GC_ROOT') or _gc_os.path.abspath(_gc_os.path.join(_gc_os.path.dirname(_gc_os.path.abspath(__file__)), '../..'))
import argparse, json, os, sys

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('--stage', choices=['online', 'replay'], required=True)
ap.add_argument('--steps', type=int, default=1500)
ap.add_argument('--policy', choices=['random', 'agent'], default='random')
args = ap.parse_args()
AGENTS_ROOT = f'{GC_ROOT}/rq1_further_agents'
OUT = f'{AGENTS_ROOT}/out/online_val'
os.makedirs(OUT, exist_ok=True)
assert os.getcwd().startswith(f'{AGENTS_ROOT}/logs'), 'run from rq1_further_agents/logs/online_val'
AGENT = f'{GC_ROOT}/rq1_reproduction/results/rl_checkpoints/opt_java__1787036086__opt_java_ppo/final_model'


def agent_fn():
    import torch
    from stable_baselines3 import PPO
    m = PPO.load(AGENT, device='cpu')
    return lambda obs: int(m.predict(obs, deterministic=True)[0])


if args.stage == 'online':
    sys.path.insert(0, f'{GC_ROOT}/green_code_upstream')
    import datasets, torch
    from src.models.rl.enviornments.env_rand import HiddenStateGenerateRandom
    ds = datasets.load_dataset('google/code_x_glue_cc_code_completion_token', name='java', split='train')
    ds = ds.map(lambda e: {'code': ' '.join(e['code'][1:-1])})
    env = HiddenStateGenerateRandom(model_id=f'{GC_ROOT}/models/opt-java', num_layers=32, device='cuda',
                                    dataset=ds, debug=False, allowed_exits=[3, 5, 7, 9, 11, 13, 15, 19, 23, 27],
                                    model_max_ctx=1024, max_new=15)
    events = [(env.current_sample, env.current_ctx, True)]
    gen = env.model.generate

    def logged(*a, **k):
        events.append((env.current_sample, env.current_ctx, 'min_new_tokens' in k))
        return gen(*a, **k)

    env.model.generate = logged
    pol = agent_fn() if args.policy == 'agent' else None
    rng = np.random.default_rng(123)
    rows = []
    obs, _ = env.reset()
    rows.append(dict(kind='reset', obs=obs[:8].tolist()))
    for i in range(args.steps):
        a = pol(obs) if pol else int(rng.integers(2))
        obs, r, d, _, _ = env.step(a)
        rows.append(dict(kind='step', a=a, r=float(r), d=bool(d), obs=None if obs is None else obs[:8].tolist(),
                         tok=env.current_token, layer=env.layer_state))
        if d:
            obs, _ = env.reset()
            rows.append(dict(kind='reset', obs=obs[:8].tolist()))
    json.dump(dict(events=events, rows=rows), open(f'{OUT}/online_{args.policy}.json', 'w'))
    np.save(f'{OUT}/events_{args.policy}.npy', np.array([(s, c, 0, 0, 0) for s, c, f in events], np.int64))
    print('ONLINE_DONE', len(events), 'generations', len(rows), 'rows')
else:
    sys.path.insert(0, f'{AGENTS_ROOT}/code')
    from replay_env import Pool, RandReplay
    d = json.load(open(f'{OUT}/online_{args.policy}.json'))
    pool = Pool(f'{AGENTS_ROOT}/data/pool_val_{args.policy}')
    env = RandReplay(pool, order='forced')
    pol = agent_fn() if args.policy == 'agent' else None
    rng = np.random.default_rng(123)
    obs, _ = env.reset()
    n = mism_r = mism_d = mism_a = 0
    maxdiff = 0.0
    it = iter(d['rows'])
    first = next(it)
    maxdiff = max(maxdiff, float(np.abs(np.array(first['obs']) - obs[:8]).max()))
    for row in it:
        if row['kind'] == 'reset':
            obs, _ = env.reset()
            maxdiff = max(maxdiff, float(np.abs(np.array(row['obs']) - obs[:8]).max()))
            continue
        a = pol(obs) if pol else int(rng.integers(2))
        mism_a += a != row['a']
        a = row['a']
        obs, r, dn, _, _ = env.step(a)
        n += 1
        mism_r += abs(r - row['r']) > 1e-5
        mism_d += dn != row['d']
        if row['obs'] is not None and not dn:
            maxdiff = max(maxdiff, float(np.abs(np.array(row['obs']) - obs[:8]).max()))
    res = dict(policy=args.policy, steps=n, reward_mismatch=int(mism_r), done_mismatch=int(mism_d),
               action_mismatch=int(mism_a), obs_max_abs_diff=maxdiff, generations_online=len(d['events']),
               generations_replay=len(env.draws))
    json.dump(res, open(f'{OUT}/replay_{args.policy}.json', 'w'))
    print('REPLAY_VALIDATION', res)
