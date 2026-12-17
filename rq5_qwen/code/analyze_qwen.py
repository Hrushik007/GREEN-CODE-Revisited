#!/usr/bin/env python3
import os as _gc_os
GC_ROOT = _gc_os.environ.get('GC_ROOT') or _gc_os.path.abspath(_gc_os.path.join(_gc_os.path.dirname(_gc_os.path.abspath(__file__)), '../..'))
import glob, json, os
import numpy as np
from scipy.stats import binomtest
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

KV_ROOT = f'{GC_ROOT}/rq4_kv_cache'
D = f'{GC_ROOT}/rq5_qwen/out/passk'
R = {}
for f in glob.glob(f'{D}/*__*.json'):
    r = json.load(open(f)); R[(r['cfg'], r['bench'])] = r


def mcnemar(a, b):
    x = np.array([q['passed'] for q in a['records']]); y = np.array([q['passed'] for q in b['records']])
    n01, n10 = int((~x & y).sum()), int((x & ~y).sum())
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return dict(a_only=n10, b_only=n01, p=float(p))


def boot(a, b, B=5000, seed=0):
    x = np.array([q['passed'] for q in a['records']], float); y = np.array([q['passed'] for q in b['records']], float)
    idx = np.random.default_rng(seed).integers(0, len(x), (B, len(x))); d = (x[idx] - y[idx]).mean(1)
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


S = {}
for (c, b), r in sorted(R.items()):
    ref = R.get(('qbase_full', b))
    e = dict(pass1=r['pass1'], E_per_problem=r['energy_J'] / r['n'], J_tok=r['J_per_token'], ms_tok=r['ms_per_token'],
             layers=r['mean_layers'], n_layers=r['n_layers'], tokens=r['tokens'], n=r['n'])
    if ref:
        e['saving_problem'] = 1 - r['energy_J'] / ref['energy_J']; e['saving_token'] = 1 - r['J_per_token'] / ref['J_per_token']
        if c != 'qbase_full':
            e['vs_base'] = dict(mcnemar(r, ref), ci=boot(r, ref))
    S[f'{c}|{b}'] = e
json.dump(S, open(f'{GC_ROOT}/rq5_qwen/out/passk_summary.json', 'w'), indent=1)

for b in ['humaneval', 'mbpp', 'humaneval_js', 'humaneval_java']:
    print(f'== {b}')
    for k, e in S.items():
        if k.endswith(b):
            v = e.get('vs_base', {})
            print(f"{k.split('|')[0]:15s} pass@1={e['pass1']:.3f} E/prob={e['E_per_problem']:6.1f}J save(prob)={e.get('saving_problem', 0) * 100:+5.1f}% "
                  f"save(tok)={e.get('saving_token', 0) * 100:+5.1f}% {e['ms_tok']:.1f}ms/tok layers={e['layers']:.1f}/{e['n_layers']} "
                  f"tok={e['tokens']} " + (f"p={v['p']:.3f} ci=[{v['ci'][0]:+.3f},{v['ci'][1]:+.3f}]" if v else ''))

plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 10, 'axes.grid': True, 'grid.linestyle': '--', 'grid.alpha': 0.45,
                     'axes.spines.top': False, 'axes.spines.right': False})
fig, axs = plt.subplots(2, 1, figsize=(5.2, 6.4), sharex=True)
CTRL = ['qanc_ctrl70', 'qanc_ctrl80', 'qanc_ctrl90', 'qanc_ctrl95', 'qanc_ctrl98']
PTS = [('qbase_full', 'Qwen2.5-Coder-1.5B, full', '#c0392b', '*', 160), ('qanc_full', 'Anchored 1.5B, full', '#1e8449', 'o', 40),
       ('qsmall_full', 'Qwen2.5-Coder-0.5B, full', '#d35400', 'v', 40), ('qanc_fix13', 'Anchored, fixed exit 13', '#117a65', 'x', 40),
       ('qanc_fix18', 'Anchored, fixed exit 18', '#117a65', '+', 50)]
for ax, b, t in zip(axs, ['humaneval', 'mbpp'], ['HumanEval', 'MBPP (3-shot)']):
    pts = sorted([S[f'{c}|{b}'] for c in CTRL if f'{c}|{b}' in S and 'saving_token' in S[f'{c}|{b}']], key=lambda e: e['saving_token'])
    if pts:
        ax.plot([e['saving_token'] * 100 for e in pts], [e['pass1'] * 100 for e in pts], 'o-', color='#1e8449', ms=4.5, lw=1.6,
                label='Train-once (target swept)')
    for c, lab, col, mk, s in PTS:
        e = S.get(f'{c}|{b}')
        if e and 'saving_token' in e:
            ax.scatter([e['saving_token'] * 100], [e['pass1'] * 100], marker=mk, color=col, s=s, zorder=4, label=lab)
    ax.set_title(t); ax.set_ylabel('pass@1 [%]')
axs[1].set_xlabel('GPU energy per token saved vs 1.5B full [%]')
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=2, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.1))
fig.tight_layout(); fig.savefig(f'{KV_ROOT}/figs/qwen_passk_tradeoff.png', dpi=200, bbox_inches='tight')
print('written')
