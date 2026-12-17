#!/usr/bin/env python3
import argparse, json
import numpy as np
import torch
import torch.nn as nn
from common import EXITS, EVAL_DOMAINS, N_LAYERS, ROOT, FeatureController, features_offline

ap = argparse.ArgumentParser()
ap.add_argument('--config', required=True, help='feature dir name, e.g. lite or lens_lens_java')
ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
ap.add_argument('--targets', type=float, nargs='+', default=[0.80, 0.85, 0.90, 0.95])
args = ap.parse_args()
from offline_lib import COST, GRID, sequential, stats, calibrate, load as _load
load = lambda s: _load(args.config, s)


tr, ca = load('ctrl_train'), load('ctrl_calib')
tests = {d: load(f'test_{d}') for d in EVAL_DOMAINS}
R = {'config': args.config, 'controllers': {}, 'conf_rule': {}, 'ppo_original': {}}

th_conf = calibrate(ca['conf'], ca, args.targets)
R['conf_rule'] = {'theta': th_conf,
                  'test': {d: {t: stats(z, sequential(z['conf'], th)) for t, th in th_conf.items()} for d, z in tests.items()}}
if 'ppo_pexit' in tr:
    R['ppo_original'] = {d: {T: stats(z, sequential(np.where(z['ppo_pexit'] > 0.5, z['ppo_pexit'], 0), T))
                             for T in [0.6, 0.9, 0.92]} for d, z in tests.items()}
R['fixed'] = {d: {l: stats(z, np.full(len(z['label']), i)) for i, l in enumerate(EXITS)} for d, z in tests.items()}
R['oracle'] = {d: stats(z, sequential(z['agree'].astype(float), 0.5)) for d, z in tests.items()}

X = tr['X'].reshape(-1, 8); y = tr['agree'].reshape(-1).astype(np.float32)
rng = np.random.default_rng(0); perm = rng.permutation(len(X)); nv = len(X) // 10
for seed in args.seeds:
    torch.manual_seed(seed)
    ctl = FeatureController().cuda()
    ctl.mu.copy_(torch.tensor(X.mean(0))); ctl.sd.copy_(torch.tensor(X.std(0) + 1e-6))
    Xt, yt = torch.tensor(X[perm[nv:]]).cuda(), torch.tensor(y[perm[nv:]]).cuda()
    Xv, yv = torch.tensor(X[perm[:nv]]).cuda(), torch.tensor(y[perm[:nv]]).cuda()
    opt = torch.optim.Adam(ctl.parameters(), lr=1e-3)
    lossf = nn.BCEWithLogitsLoss(); best, best_sd = 1e9, None
    g = torch.Generator(device='cuda').manual_seed(seed)
    for ep in range(30):
        idx = torch.randperm(len(Xt), device='cuda', generator=g)
        for i in range(0, len(idx), 4096):
            b = idx[i:i + 4096]
            loss = lossf(ctl.net((Xt[b] - ctl.mu) / ctl.sd).squeeze(-1), yt[b])
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            vl = lossf(ctl.net((Xv - ctl.mu) / ctl.sd).squeeze(-1), yv).item()
        if vl < best:
            best, best_sd = vl, {k: v.clone() for k, v in ctl.state_dict().items()}
    ctl.load_state_dict(best_sd)
    with torch.no_grad():
        score = lambda z: ctl.prob(torch.tensor(z['X']).cuda()).cpu().numpy()
        th = calibrate(score(ca), ca, args.targets)
        test = {d: {t: stats(z, sequential(score(z), h)) for t, h in th.items()} for d, z in tests.items()}
        from sklearn.metrics import roc_auc_score
        auc = {d: float(roc_auc_score(z['agree'].reshape(-1), score(z).reshape(-1))) for d, z in tests.items()}
    torch.save({'state': ctl.state_dict(), 'theta': th}, f'{ROOT}/ckpt/controller_{args.config}_s{seed}.pt')
    R['controllers'][seed] = {'val_bce': best, 'theta': th, 'test': test, 'auc_agree': auc}
    print(f'seed {seed}: val_bce={best:.4f} theta={th} AUC={ {d: round(a, 3) for d, a in auc.items()} }', flush=True)

json.dump(R, open(f'{ROOT}/out/offline_{args.config}.json', 'w'), indent=1)
print(f'\n=== offline test (teacher-forced), config={args.config}, target agreement 0.90 ===')
for d in EVAL_DOMAINS:
    c = [R['controllers'][s]['test'][d][0.90] for s in args.seeds]
    cf = R['conf_rule']['test'][d][0.90]
    o = R['oracle'][d]
    line = (f'{d:15s} full_acc={c[0]["full_acc"]:.3f} | ctrl acc={np.mean([x["acc"] for x in c]):.3f} '
            f'agree={np.mean([x["agree"] for x in c]):.3f} save={np.mean([x["compute_saving"] for x in c]):.3f} '
            f'(sd {np.std([x["compute_saving"] for x in c]):.3f}) | conf acc={cf["acc"]:.3f} agree={cf["agree"]:.3f} '
            f'save={cf["compute_saving"]:.3f} | oracle save={o["compute_saving"]:.3f}')
    if R['ppo_original']:
        p = R['ppo_original'][d][0.9]
        line += f' | GC-PPO acc={p["acc"]:.3f} save={p["compute_saving"]:.3f}'
    print(line)
