#!/usr/bin/env python3
import os as _gc_os
GC_ROOT = _gc_os.environ.get('GC_ROOT') or _gc_os.path.abspath(_gc_os.path.join(_gc_os.path.dirname(_gc_os.path.abspath(__file__)), '../..'))
import glob, json
import numpy as np
from scipy.stats import binomtest
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PARTIAL_ROOT = f'{GC_ROOT}/rq5_partial_completion'
REF = {'qwen': 'qbase_full', 'opt': 'base_full'}
R = {}
for f in glob.glob(f'{PARTIAL_ROOT}/out/partial/*__*.json'):
    r = json.load(open(f)); R[(r['cfg'], r['lang'])] = r


def paired(a, b, key):
    ib = {x['id']: x for x in b['records']}
    return a, ib


def tests(a, b, B=5000, seed=0):
    ib = {x['id']: i for i, x in enumerate(b['records'])}
    ia = [i for i, x in enumerate(a['records']) if x['id'] in ib]
    jb = [ib[a['records'][i]['id']] for i in ia]
    x = np.array([a['records'][i]['passed'] for i in ia]); y = np.array([b['records'][j]['passed'] for j in jb])
    n01, n10 = int((~x & y).sum()), int((x & ~y).sum())
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    ra = np.array(a['metrics']['rougeL_per_sample'])[ia]; rb = np.array(b['metrics']['rougeL_per_sample'])[jb]
    idx = np.random.default_rng(seed).integers(0, len(ia), (B, len(ia)))
    dp = (x[idx].astype(float) - y[idx]).mean(1); dr = (ra[idx] - rb[idx]).mean(1)
    ci = lambda d: [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
    return dict(n=len(ia), pass_d=float(x.mean() - y.mean()), pass_ci=ci(dp), mcnemar_p=float(p), a_only=n10, ref_only=n01,
                rougeL_d=float(ra.mean() - rb.mean()), rougeL_ci=ci(dr))


S = {}
for (c, l), r in sorted(R.items()):
    m = r['metrics']
    e = dict(family=r['family'], n=r['n'], pass1=r['pass1'], rougeL=m['rougeL'], bleu=m['bleu'], chrf=m['chrf'],
             codebleu=m['codebleu'], em=m['em'], es=m['es'], line_em=m['line_em'], E_item=r['energy_J'] / r['n'],
             J_tok=r['J_per_token'], ms_tok=r['ms_per_token'], layers=r['mean_layers'], n_layers=r['n_layers'],
             tok_item=r['tokens'] / r['n'], closed=r['closed'])
    ref = R.get((REF[r['family']], l))
    if ref:
        e['saving_item'] = 1 - r['energy_J'] / ref['energy_J']
        e['saving_tok'] = 1 - r['J_per_token'] / ref['J_per_token']
        if c != REF[r['family']]:
            e['vs_ref'] = tests(r, ref)
    S[f'{c}|{l}'] = e
json.dump(S, open(f'{PARTIAL_ROOT}/out/partial_summary.json', 'w'), indent=1)

for fam in ['qwen', 'opt']:
    for l in ['python', 'js', 'java']:
        rows = [(k, e) for k, e in S.items() if e['family'] == fam and k.endswith('|' + l)]
        if not rows:
            continue
        print(f'== {fam} {l}')
        for k, e in rows:
            v = e.get('vs_ref')
            print(f"{k.split('|')[0]:14s} pass={e['pass1'] * 100:5.1f} rL={e['rougeL']:.3f} bleu={e['bleu']:.3f} chrF={e['chrf']:5.1f} "
                  f"cb={e['codebleu']:.3f} EM={e['em']:.3f} ES={e['es']:.3f} lineEM={e['line_em']:.2f} E/item={e['E_item']:6.1f} "
                  f"S_item={e.get('saving_item', 0) * 100:+6.1f}% S_tok={e.get('saving_tok', 0) * 100:+5.1f}% "
                  f"{e['ms_tok']:.1f}ms layers={e['layers']:.1f} closed={e['closed']:.2f} tok/item={e['tok_item']:.0f} "
                  + (f"| dpass={v['pass_d'] * 100:+.1f} p={v['mcnemar_p']:.3g} drL={v['rougeL_d']:+.3f}" if v else ''))

plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 9.5, 'axes.grid': True, 'grid.linestyle': '--', 'grid.alpha': 0.45,
                     'axes.spines.top': False, 'axes.spines.right': False})
LN = {'python': 'Python', 'js': 'JavaScript', 'java': 'Java'}
STY = {'qbase_full': ('Qwen2.5-Coder-1.5B, full (ref.)', '#c0392b', '*', 150), 'qsmall_full': ('Qwen2.5-Coder-0.5B', '#d35400', 'v', 40),
       'qanc_full': ('Anchored 1.5B, full', '#1e8449', 'o', 40), 'qanc_fix18': ('Anchored, fixed exit 18', '#117a65', '+', 50),
       'qanc_fix13': ('Anchored, fixed exit 13', '#117a65', 'x', 40)}
CTRL = ['qanc_ctrl80', 'qanc_ctrl90', 'qanc_ctrl95', 'qanc_ctrl98']
fig, axs = plt.subplots(2, 3, figsize=(10.5, 5.6), sharey='row')
for j, l in enumerate(['python', 'js', 'java']):
    for i, (met, lab) in enumerate([('pass1', 'pass@1 [%]'), ('rougeL', 'RougeL')]):
        ax = axs[i, j]; sc = 100 if met == 'pass1' else 1
        pts = [S[f'{c}|{l}'] for c in CTRL if f'{c}|{l}' in S and 'saving_item' in S[f'{c}|{l}']]
        if pts:
            ax.plot([p['saving_item'] * 100 for p in pts], [p[met] * sc for p in pts], 'o-', color='#1e8449', ms=4, lw=1.5,
                    label='Train-once, target 0.8-0.98')
        for c, (name, col, mk, s) in STY.items():
            e = S.get(f'{c}|{l}')
            if e and 'saving_item' in e:
                ax.scatter([e['saving_item'] * 100], [e[met] * sc], marker=mk, color=col, s=s, zorder=4, label=name)
        ax.axvline(0, color='#888', lw=0.7)
        if i == 0:
            ax.set_title(LN[l])
        if j == 0:
            ax.set_ylabel(lab)
        if i == 1:
            ax.set_xlabel('GPU energy per item saved vs 1.5B full [%]')
h, lb = axs[0, 0].get_legend_handles_labels()
fig.legend(h, lb, loc='lower center', ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.07))
fig.tight_layout(); fig.savefig(f'{PARTIAL_ROOT}/figs/partial_tradeoff.png', dpi=200, bbox_inches='tight')
print('written')
