#!/usr/bin/env python3
import os as _gc_os
GC_ROOT = _gc_os.environ.get('GC_ROOT') or _gc_os.path.abspath(_gc_os.path.join(_gc_os.path.dirname(_gc_os.path.abspath(__file__)), '..'))
import json, re, glob, collections, sys
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

OUT = f'{GC_ROOT}/rq1_rq2_diagnostics/out'
DOMAINS = ['java_xglue', 'java_csn', 'javascript_csn', 'go_csn']
NICE = {'java_xglue': 'Java (XGlue)', 'java_csn': 'Java (CSN)', 'javascript_csn': 'JS (CSN)', 'go_csn': 'Go (CSN)'}
EXITS = [3, 5, 7, 9, 11, 13, 15, 19, 23, 27]
LAYERS = EXITS + [31]
COST = np.array([l + 1 for l in EXITS] + [32])
THRESHOLDS = [0.6, 0.8, 0.9, 0.92]
rng = np.random.default_rng(0)


def load(bb, d):
    f = f'{OUT}/tf_{bb}_{d}.npz'
    try:
        return dict(np.load(f))
    except FileNotFoundError:
        return None


def boot_ci(per_sample_vals, weights=None, B=1000):
    s = np.array([v[0] for v in per_sample_vals]); c = np.array([v[1] for v in per_sample_vals])
    idx = rng.integers(0, len(s), (B, len(s)))
    est = s[idx].sum(1) / np.maximum(c[idx].sum(1), 1)
    return float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))


def cluster_ci(x, samples):
    _, inv = np.unique(samples, return_inverse=True)
    s = np.bincount(inv, weights=x.astype(float)); c = np.bincount(inv)
    return boot_ci(list(zip(s, c)))


def simulate(exit_mask):
    first = np.where(exit_mask.any(1), exit_mask.argmax(1), len(EXITS))
    return first


def policy_stats(D, choice):
    n = len(choice)
    corr = D['correct'][np.arange(n), choice]
    agree = (D['pred'][np.arange(n), choice] == D['pred'][:, -1])
    return dict(acc=float(corr.mean()), acc_ci=cluster_ci(corr, D['sample']), agree=float(agree.mean()),
                mean_layers=float(COST[choice].mean()), frac_L3=float((choice == 0).mean()),
                frac_full=float((choice == len(EXITS)).mean()),
                compute_frac=float(COST[choice].mean() / 32))


KW = set('abstract assert boolean break byte case catch char class const continue default do double else enum extends '
         'final finally float for goto if implements import instanceof int interface long native new package private '
         'protected public return short static strictfp super switch synchronized this throw throws transient try void '
         'volatile while var let function typeof undefined null true false async await yield of in delete export from '
         'func go chan defer map range select struct type fallthrough nil string error'.split())


def categorize(tok_strs):
    cats = []
    for s in tok_strs:
        t = s.strip()
        if t == '':
            cats.append('whitespace')
        elif re.fullmatch(r'[\W_]+', t):
            cats.append('punct')
        elif t in KW:
            cats.append('keyword')
        else:
            cats.append('ident/lit')
    return np.array(cats)


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(f'{GC_ROOT}/models/opt-java', use_fast=False)
    R = {'domains': {}, 'notes': []}
    TJ = {d: load('opt-java', d) for d in DOMAINS}
    TB = {d: load('opt-base', d) for d in DOMAINS}
    TJ = {d: v for d, v in TJ.items() if v is not None}
    ref = TJ['java_xglue']

    conf_tau = {}
    j = ref
    agent_j = simulate((j['p_exit'][:, :10] > 0.9))
    target_layers = COST[agent_j].mean()
    grid = np.linspace(0.05, 0.999, 400)
    best = min(grid, key=lambda t: abs(COST[simulate(j['conf'][:, :10] >= t)].mean() - target_layers))
    conf_tau['compute_matched'] = float(best)
    for t in grid:
        ch = simulate(j['conf'][:, :10] >= t)
        if (j['pred'][np.arange(len(ch)), ch] == j['pred'][:, -1]).mean() >= 0.90:
            conf_tau['agree90'] = float(t); break
    R['conf_tau_calibrated_on_java_xglue'] = conf_tau

    for d, D in TJ.items():
        r = {}
        N = len(D['label'])
        r['n_tokens'] = int(N); r['n_samples'] = int(len(np.unique(D['sample'])))
        r['mean_ctx_tokens'] = float(D['ctx_len'].mean()); r['median_ctx_tokens'] = float(np.median(D['ctx_len']))
        r['acc_per_layer'] = D['correct'].mean(0).tolist()
        r['agree_final_per_layer'] = (D['pred'] == D['pred'][:, -1:]).mean(0).tolist()
        r['retention_per_layer'] = (D['correct'].mean(0) / D['correct'][:, -1].mean()).tolist()
        r['nll_per_layer'] = (-D['label_logprob'].mean(0)).tolist()
        r['acc_final_ci'] = cluster_ci(D['correct'][:, -1], D['sample'])
        r['acc_L3_ci'] = cluster_ci(D['correct'][:, 0], D['sample'])
        if TB.get(d) is not None:
            B = TB[d]
            r['base_acc_per_layer'] = B['correct'].mean(0).tolist()
            r['base_nll_per_layer'] = (-B['label_logprob'].mean(0)).tolist()
            r['base_acc_final_ci'] = cluster_ci(B['correct'][:, -1], B['sample'])
        pol = {}
        for T in THRESHOLDS:
            pol[f'agent_T{T}'] = policy_stats(D, simulate(D['p_exit'][:, :10] > max(T, 0.5)))
        pol['fixed_L3'] = policy_stats(D, np.zeros(N, int))
        for k, l in [(5, 'fixed_L13'), (8, 'fixed_L23'), (9, 'fixed_L27')]:
            pol[l] = policy_stats(D, np.full(N, k))
        pol['full'] = policy_stats(D, np.full(N, 10))
        agree_mask = (D['pred'][:, :10] == D['pred'][:, -1:])
        pol['oracle_agree_final'] = policy_stats(D, simulate(agree_mask))
        pol['oracle_correct'] = policy_stats(D, simulate(D['correct'][:, :10]))
        for name, t in conf_tau.items():
            pol[f'conf_{name}(tau={t:.3f})'] = policy_stats(D, simulate(D['conf'][:, :10] >= t))
        for t in grid:
            ch = simulate(D['conf'][:, :10] >= t)
            if (D['pred'][np.arange(N), ch] == D['pred'][:, -1]).mean() >= 0.90:
                pol[f'conf_agree90_own_lang(tau={t:.3f})'] = policy_stats(D, ch); break
        r['policies'] = pol
        auc = {}
        for i, l in enumerate(EXITS):
            y_c = D['correct'][:, i]; y_a = agree_mask[:, i]
            def _auc(y, s):
                return float(roc_auc_score(y, s)) if 0 < y.mean() < 1 else float('nan')
            auc[l] = dict(agent_vs_correct=_auc(y_c, D['p_exit'][:, i]), conf_vs_correct=_auc(y_c, D['conf'][:, i]),
                          agent_vs_agree=_auc(y_a, D['p_exit'][:, i]), conf_vs_agree=_auc(y_a, D['conf'][:, i]),
                          mean_p_exit=float(D['p_exit'][:, i].mean()),
                          frac_p_exit_gt_0p9=float((D['p_exit'][:, i] > 0.9).mean()),
                          base_rate_correct=float(y_c.mean()))
        r['agent_auc_per_layer'] = auc
        ch = simulate(D['p_exit'][:, :10] > 0.9)
        at3 = ch == 0
        r['agent_T0.9_L3'] = dict(
            frac_tokens=float(at3.mean()),
            acc_at_L3_given_exit=float(D['correct'][at3, 0].mean()),
            acc_final_on_same_tokens=float(D['correct'][at3, -1].mean()),
            harmful_exit_rate=float((~D['correct'][at3, 0] & D['correct'][at3, -1]).mean()),
            exits_when_L3_disagrees_with_final=float((~agree_mask[at3, 0]).mean()))
        r['corr_pexit_conf_L3'] = float(np.corrcoef(D['p_exit'][:, 0], D['conf'][:, 0])[0, 1])
        strs = tok.convert_ids_to_tokens(D['label'].tolist())
        strs = [tok.convert_tokens_to_string([s]) for s in strs]
        cats = categorize(strs)
        comp = {}
        for c in ['punct', 'keyword', 'ident/lit', 'whitespace']:
            m = cats == c
            comp[c] = dict(share=float(m.mean()), acc_L3=float(D['correct'][m, 0].mean()) if m.any() else None,
                           acc_final=float(D['correct'][m, -1].mean()) if m.any() else None,
                           acc_agent=float(D['correct'][m, ch[m]].mean()) if m.any() else None)
        r['token_categories'] = comp
        bins = [0, 16, 32, 64, 128, 256, 10_000]
        cl = {}
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (D['ctx_len'] >= lo) & (D['ctx_len'] < hi)
            if m.sum() >= 100:
                cl[f'{lo}-{hi}'] = dict(n=int(m.sum()), acc_final=float(D['correct'][m, -1].mean()),
                                        acc_L3=float(D['correct'][m, 0].mean()),
                                        acc_agent=float(D['correct'][m, ch[m]].mean()))
        r['by_context_len'] = cl
        R['domains'][d] = r

    jc = R['domains']['java_xglue']['token_categories']
    for d in R['domains']:
        tc = R['domains'][d]['token_categories']
        adj = {}
        for k in ['acc_L3', 'acc_final', 'acc_agent']:
            adj[k] = sum(tc[c]['share'] * (jc[c][k] or 0) for c in tc)
        R['domains'][d]['java_acc_reweighted_to_this_composition'] = adj

    dec = {}
    A = lambda d, k: R['domains'][d]['policies'][k]['acc']
    for d in ['javascript_csn', 'go_csn']:
        if d not in R['domains'] or 'java_csn' not in R['domains']:
            continue
        x = dict(
            agent_java_xglue=A('java_xglue', 'agent_T0.9'), agent_target=A(d, 'agent_T0.9'),
            full_java_xglue=A('java_xglue', 'full'), full_java_csn=A('java_csn', 'full'), full_target=A(d, 'full'),
            agent_java_csn=A('java_csn', 'agent_T0.9'))
        x['total_gap'] = x['agent_java_xglue'] - x['agent_target']
        x['dataset_shift_backbone'] = x['full_java_xglue'] - x['full_java_csn']
        x['language_shift_backbone'] = x['full_java_csn'] - x['full_target']
        pen = lambda dd: A(dd, 'full') - A(dd, 'agent_T0.9')
        x['exit_penalty_java_xglue'] = pen('java_xglue'); x['exit_penalty_java_csn'] = pen('java_csn')
        x['exit_penalty_target'] = pen(d)
        x['exit_penalty_change_dataset'] = pen('java_xglue') - pen('java_csn')
        x['exit_penalty_change_language'] = pen('java_csn') - pen(d)
        if TB.get(d) is not None and TB.get('java_xglue') is not None:
            x['base_full_target'] = R['domains'][d]['base_acc_per_layer'][-1]
            x['forgetting_target'] = x['base_full_target'] - x['full_target']
            x['base_full_java_xglue'] = R['domains']['java_xglue']['base_acc_per_layer'][-1]
            x['forgetting_java_xglue'] = x['base_full_java_xglue'] - x['full_java_xglue']
        x['relative_retention_agent_over_full'] = {dd: A(dd, 'agent_T0.9') / A(dd, 'full')
                                                   for dd in ['java_xglue', 'java_csn', d]}
        dec[d] = x
    R['gap_decomposition_token_acc'] = dec

    val = {}
    for d, folder in [('java_xglue', 'replication/opt_java'), ('javascript_csn', 'transfer/javascript'),
                      ('go_csn', 'transfer/go')]:
        if d not in TJ:
            continue
        for T in [0.6, 0.9]:
            pat = {'java_xglue': f'eval_rl_model_opt27b_thresh_{T}_0.2ctx_1000samples_15maxnew_java_exit_layers.json',
                   'javascript_csn': f'eval_gc_thresh_{T}_javascript_exit_layers.json',
                   'go_csn': f'eval_gc_thresh_{T}_go_exit_layers.json'}[d]
            try:
                L = json.load(open(f'{GC_ROOT}/rq1_reproduction/results/{folder}/{pat}'))
            except FileNotFoundError:
                continue
            gen_L3 = float(np.mean(np.array(L) == 3))
            gen_layers = float(np.mean([min(l + 1, 32) for l in L]))
            sim = R['domains'][d]['policies'][f'agent_T{T}']
            val[f'{d}_T{T}'] = dict(generation_frac_L3=gen_L3, sim_frac_L3=sim['frac_L3'],
                                    generation_mean_layers=gen_layers, sim_mean_layers=sim['mean_layers'])
    R['simulator_validation'] = val

    H = {}
    for d in DOMAINS:
        try:
            z = np.load(f'{OUT}/hidden_opt-java_{d}.npz'); H[d] = z['h'].astype(np.float32)
        except FileNotFoundError:
            pass
    shift = {}
    if 'java_xglue' in H:
        from stable_baselines3 import PPO
        import torch
        pol_ = PPO.load(f'{GC_ROOT}/rq1_reproduction/results/rl_checkpoints/opt_java__1787036086__opt_java_ppo/final_model',
                        device='cpu').policy
        W1 = pol_.mlp_extractor.policy_net[0].weight.detach().numpy()
        Hs = H['java_xglue']
        for d in H:
            if d == 'java_xglue':
                continue
            Ht = H[d]; n = min(len(Hs), len(Ht), 2000)
            per = {}
            for i, l in enumerate(EXITS):
                if l not in (3, 9, 15, 27):
                    continue
                a = Hs[rng.choice(len(Hs), n, replace=False), i]; b = Ht[rng.choice(len(Ht), n, replace=False), i]
                X = np.concatenate([a, b]); y = np.r_[np.zeros(n), np.ones(n)]
                clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, C=0.05))
                acc = float(cross_val_score(clf, X, y, cv=3).mean())
                mu = np.linalg.norm(a.mean(0) - b.mean(0)) / np.sqrt(a.var(0).sum())
                pa, pb = a @ W1.T, b @ W1.T
                mu_agent = np.linalg.norm(pa.mean(0) - pb.mean(0)) / np.sqrt(pa.var(0).sum())
                per[l] = dict(domain_clf_acc=acc, norm_mean_shift=float(mu), norm_mean_shift_agent_proj=float(mu_agent),
                              mean_norm_src=float(np.linalg.norm(a, axis=1).mean()),
                              mean_norm_tgt=float(np.linalg.norm(b, axis=1).mean()))
            shift[f'java_xglue_vs_{d}'] = per
    R['representation_shift'] = shift

    json.dump(R, open(f'{OUT}/diagnostics.json', 'w'), indent=1)
    print(json.dumps({k: R[k] for k in ['conf_tau_calibrated_on_java_xglue', 'simulator_validation',
                                        'gap_decomposition_token_acc']}, indent=1))
    for d, r in R['domains'].items():
        print(f'\n=== {d} tokens={r["n_tokens"]} ctx_mean={r["mean_ctx_tokens"]:.0f} median={r["median_ctx_tokens"]:.0f}')
        print(' acc/layer   ', ' '.join(f'{v:.3f}' for v in r['acc_per_layer']))
        print(' retention   ', ' '.join(f'{v:.2f}' for v in r['retention_per_layer']))
        if 'base_acc_per_layer' in r:
            print(' base acc    ', ' '.join(f'{v:.3f}' for v in r['base_acc_per_layer']))
        for k, p in r['policies'].items():
            print(f'  {k:38s} acc={p["acc"]:.3f} [{p["acc_ci"][0]:.3f},{p["acc_ci"][1]:.3f}] agree={p["agree"]:.3f} '
                  f'layers={p["mean_layers"]:.1f} L3={p["frac_L3"]:.2f}')
        a3 = r['agent_auc_per_layer'][3]
        print(f'  AUC@L3 agent_vs_correct={a3["agent_vs_correct"]:.3f} conf_vs_correct={a3["conf_vs_correct"]:.3f} '
              f'agent_vs_agree={a3["agent_vs_agree"]:.3f} conf_vs_agree={a3["conf_vs_agree"]:.3f} '
              f'frac p_exit>0.9 @L3={a3["frac_p_exit_gt_0p9"]:.3f}')
        print('  agent L3 exits:', r['agent_T0.9_L3'], ' corr(p_exit,conf)@L3=', round(r['corr_pexit_conf_L3'], 3))
        print('  token cats:', {c: (round(v['share'], 3), round(v['acc_L3'] or 0, 3), round(v['acc_final'] or 0, 3))
                                for c, v in r['token_categories'].items()})
        print('  java reweighted:', {k: round(v, 3) for k, v in r['java_acc_reweighted_to_this_composition'].items()})
        print('  by ctx len:', r['by_context_len'])
    print('\nshift:', json.dumps(R['representation_shift'], indent=1))


if __name__ == '__main__':
    main()
