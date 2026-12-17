#!/usr/bin/env python3
import argparse, json, os
import datasets
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from qcommon import (NL, QDIR, QEXITS, FeatureController, SubsetLowRankHead, dist_stats, features_offline, load_q,
                     load_qadapters, tokenizer)

ap = argparse.ArgumentParser()
ap.add_argument('--run', default='qanc_a5')
ap.add_argument('--rank', type=int, default=256)
ap.add_argument('--subset', type=int, default=32768)
ap.add_argument('--targets', type=float, nargs='+', default=[0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98])
args = ap.parse_args()
tok = tokenizer()
m = load_q(f'anchored:{args.run}'); ad = load_qadapters(args.run); mm = m.model
COST = np.array([l + 1 for l in QEXITS] + [NL])
rows = list(datasets.load_dataset('code_search_net', 'java', split='validation').select(range(4000))['whole_func_string'])


def items(lo, hi, seed):
    rng = np.random.default_rng(seed); out = []
    for c in rows[lo:hi]:
        ids = tok(c)['input_ids'][:1024]; ctx = int(len(ids) * rng.uniform(0.1, 0.6))
        if 0 < ctx < len(ids):
            out.append((ids, ctx))
    return out


sets = {'ctrl_train': items(0, 3000, 0), 'ctrl_calib': items(3000, 4000, 1)}

lr_path = f'{QDIR}/ckpt/lowrank_{args.run}.pt'
if not os.path.exists(lr_path):
    xs = []
    with torch.no_grad():
        for ids, ctx in sets['ctrl_train'][:600]:
            end = min(len(ids), ctx + 15)
            hs = m(input_ids=torch.tensor([ids[:end]], device='cuda'), output_hidden_states=True).hidden_states
            for l in QEXITS:
                xs.append(mm.norm(ad(hs[l + 1][0, ctx - 1:end - 1], l)).float())
    X = torch.cat(xs)
    C = (X.T @ X) / len(X)
    ev, evec = torch.linalg.eigh(C)
    Q = evec[:, torch.argsort(ev, descending=True)[:args.rank]].T.contiguous()
    S = torch.arange(args.subset, device='cuda')
    W = m.lm_head.weight.float()
    P = (W[S] @ Q.T).contiguous()
    full = torch.cat([(X[i:i + 4096] @ W.T).argmax(-1) for i in range(0, len(X), 4096)])
    cov = float((full < args.subset).float().mean())
    torch.save({'P': P.half().cpu(), 'Q': Q.half().cpu(), 'S': S.cpu(), 'rank': args.rank, 'java_top1_in_S': cov}, lr_path)
    print(f'low-rank head r={args.rank}, |S|={args.subset}: Java exit top-1 inside S = {cov:.3f}', flush=True)
LR = SubsetLowRankHead(lr_path)

fdir = f'{QDIR}/features/{args.run}'; os.makedirs(fdir, exist_ok=True)
for name, its in sets.items():
    fn = f'{fdir}/{name}.npz'
    if os.path.exists(fn):
        continue
    rec = {k: [] for k in ['conf', 'margin', 'ent', 'top1', 'atop1', 'pprev', 'final_top1', 'label']}
    with torch.no_grad():
        for ids, ctx in its:
            end = min(len(ids), ctx + 15)
            x = torch.tensor([ids[:end]], device='cuda')
            o = m(input_ids=x, output_hidden_states=True)
            pos = torch.arange(ctx - 1, end - 1, device='cuda')
            final = o.logits[0, pos].argmax(-1)
            cs, ms, es, ts, ats, pps, prev = [], [], [], [], [], [], None
            for l in QEXITS:
                xe = mm.norm(ad(o.hidden_states[l + 1][0, pos], l))
                dl = F.log_softmax(LR(xe).float(), -1)
                c, mg, e, t = dist_stats(dl)
                cs.append(c); ms.append(mg); es.append(e); ats.append(t); ts.append(m.lm_head(xe).argmax(-1))
                pps.append(torch.zeros_like(c) if prev is None else dl.gather(-1, prev[:, None])[:, 0].exp()); prev = t
            for k, v in [('conf', cs), ('margin', ms), ('ent', es), ('top1', ts), ('atop1', ats), ('pprev', pps)]:
                rec[k].append(torch.stack(v, 1).float().cpu().numpy() if k not in ('top1', 'atop1') else torch.stack(v, 1).cpu().numpy())
            rec['final_top1'].append(final.cpu().numpy()); rec['label'].append(x[0, ctx:end].cpu().numpy())
    np.savez_compressed(fn, **{k: np.concatenate(v) for k, v in rec.items()})


def load(name):
    z = dict(np.load(f'{fdir}/{name}.npz'))
    z['X'] = features_offline(z['conf'], z['margin'], z['ent'], z['atop1'], z['pprev'])
    z['agree'] = z['top1'] == z['final_top1'][:, None]
    return z


def sequential(score, th):
    mk = score >= th
    return np.where(mk.any(1), mk.argmax(1), len(QEXITS))


def stats(z, ch):
    n = len(ch)
    pred = np.where(ch < len(QEXITS), z['top1'][np.arange(n), np.minimum(ch, len(QEXITS) - 1)], z['final_top1'])
    return dict(agree=float((pred == z['final_top1']).mean()), acc=float((pred == z['label']).mean()),
                compute_saving=float(1 - COST[ch].mean() / NL))


GRID = np.concatenate([np.linspace(0.05, 0.95, 91), np.linspace(0.951, 0.9995, 50)])


def calibrate(score, z, targets):
    out = {}
    for t in targets:
        out[t] = next((float(th) for th in GRID if stats(z, sequential(score, th))['agree'] >= t), 1.01)
    return out


tr, ca = load('ctrl_train'), load('ctrl_calib')
print('Java calib exit agreement with final:', dict(zip(QEXITS, np.round(ca['agree'].mean(0), 3))), flush=True)
X = tr['X'].reshape(-1, 8); y = tr['agree'].reshape(-1).astype(np.float32)
perm = np.random.default_rng(0).permutation(len(X)); nv = len(X) // 10
R = {'run': args.run, 'controllers': {}}
for seed in [0, 1, 2]:
    torch.manual_seed(seed)
    ctl = FeatureController().cuda()
    ctl.mu.copy_(torch.tensor(X.mean(0))); ctl.sd.copy_(torch.tensor(X.std(0) + 1e-6))
    Xt, yt = torch.tensor(X[perm[nv:]]).cuda(), torch.tensor(y[perm[nv:]]).cuda()
    Xv, yv = torch.tensor(X[perm[:nv]]).cuda(), torch.tensor(y[perm[:nv]]).cuda()
    opt = torch.optim.Adam(ctl.parameters(), lr=1e-3); lossf = nn.BCEWithLogitsLoss(); best, best_sd = 1e9, None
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
        sc = ctl.prob(torch.tensor(ca['X']).cuda()).cpu().numpy()
    th = calibrate(sc, ca, args.targets)
    R['controllers'][seed] = {'val_bce': best, 'theta': th, 'calib': {t: stats(ca, sequential(sc, h)) for t, h in th.items()}}
    torch.save({'state': ctl.state_dict(), 'theta': th}, f'{QDIR}/ckpt/controller_{args.run}_s{seed}.pt')
    print(f'seed {seed}: bce {best:.4f} ' + ' '.join(f"{t}:{h:.3f}/save{R['controllers'][seed]['calib'][t]['compute_saving']:.2f}"
                                                     for t, h in th.items()), flush=True)
json.dump(R, open(f'{QDIR}/out/controller_{args.run}.json', 'w'), indent=1)
print('CONTROLLER_DONE', flush=True)
