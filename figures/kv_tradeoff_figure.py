#!/usr/bin/env python3
import os as _gc_os
GC_ROOT = _gc_os.environ.get('GC_ROOT') or _gc_os.path.abspath(_gc_os.path.join(_gc_os.path.dirname(_gc_os.path.abspath(__file__)), '..'))
import argparse, glob, json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument('--tag', default='kv')
args = ap.parse_args()
KV_ROOT = f'{GC_ROOT}/rq4_kv_cache'
GEN = f'{KV_ROOT}/out/gen/{args.tag}'
FIG = f'{GC_ROOT}/figures/out'; os.makedirs(FIG, exist_ok=True)
L = ['java_xglue', 'java_csn', 'javascript_csn', 'go_csn', 'python_csn', 'php_csn', 'ruby_csn']
NEW = ['javascript_csn', 'go_csn', 'python_csn', 'php_csn', 'ruby_csn']
NAME = {'java_xglue': 'Java (CodeXGLUE)', 'java_csn': 'Java (CSN)', 'javascript_csn': 'JavaScript', 'go_csn': 'Go',
        'python_csn': 'Python*', 'php_csn': 'PHP*', 'ruby_csn': 'Ruby*'}
plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 10, 'axes.grid': True, 'grid.linestyle': '--',
                     'grid.alpha': 0.45, 'axes.axisbelow': True, 'axes.spines.top': False, 'axes.spines.right': False})
_cache = {}


def raw(cfg, dom, gen=GEN):
    f = f'{gen}/{cfg}__{dom}.json'
    if f not in _cache:
        _cache[f] = json.load(open(f)) if os.path.exists(f) else None
    return _cache[f]


def get(cfg, dom, gen=GEN):
    r = raw(cfg, dom, gen)
    if r is None:
        return None
    m = r['metrics']
    return dict(rougeL=m['rougeL'], bleu=m['bleu'], chrf=m['chrf'], codebleu=m.get('codebleu'), E=m['total_energy'] / r['n'],
                t=m['total_time'] / r['n'], layers=m['mean_layers_run'], n=r['n'],
                ms_tok=1000 * m['total_time'] / sum(r['n_new']), J_tok=m['total_energy'] / sum(r['n_new']))


def paired(a, b, dom, B=2000, seed=0):
    ra, rb = raw(a, dom), raw(b, dom)
    if ra is None or rb is None:
        return None
    x, y = np.array(ra['metrics']['rougeL_per_sample']), np.array(rb['metrics']['rougeL_per_sample'])
    ea, eb = np.array(ra['energy']), np.array(rb['energy'])
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(x), (B, len(x)))
    d = (x[idx] - y[idx]).mean(1)
    return dict(d=float(x.mean() - y.mean()), ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
                p=float(min(1, 2 * min((d <= 0).mean(), (d >= 0).mean()))), saving=float(1 - ea.sum() / eb.sum()))


S = {'cells': {}, 'pairs': {}, 'seeds': {}, 'repeats': {}}
cfgs = sorted({os.path.basename(f).split('__')[0] for f in glob.glob(f'{GEN}/*.json')})
for c in cfgs:
    for d in L:
        g = get(c, d)
        b = get('base_full', d)
        if g is None:
            continue
        if b is not None:
            g['saving'] = 1 - g['E'] / b['E']; g['retained'] = g['rougeL'] / b['rougeL']
        S['cells'][f'{c}|{d}'] = g
for a, b in [('anc_ctrl90', 'base_full'), ('anc_ctrl80', 'base_full'), ('anc_ctrl90', 'lite_full'), ('anc_ctrl90', 'lite_gc'),
             ('lite_gc', 'base_full'), ('anc_ctrl90', 'base16_full'), ('anc16_ctrl90', 'base16_full'), ('anc16_ctrl90', 'anc16_full'),
             ('anc_ctrl90', 'opt13_full'), ('anc_ctrl90', 'lite_fix3'), ('anc_tgt95', 'base_full')]:
    for d in L:
        p = paired(a, b, d)
        if p:
            S['pairs'][f'{a} vs {b}|{d}'] = p
for t in ['90', '80']:
    for d in L:
        v = [get(f'anc_ctrl{t}{s}', d) for s in ['', 's1', 's2']]
        if all(v):
            S['seeds'][f'ctrl{t}|{d}'] = dict(rougeL=[x['rougeL'] for x in v], saving=[x.get('saving', 1 - x['E'] / get('base_full', d)['E']) for x in v])
for c in ['base_full', 'anc_ctrl90', 'lite_gc']:
    for d in ['java_xglue', 'javascript_csn', 'python_csn']:
        v = [get(c, d, f'{KV_ROOT}/out/gen/{t}') for t in ['kv', 'kv_rep2', 'kv_rep3']]
        if all(v):
            e = np.array([x['E'] for x in v])
            S['repeats'][f'{c}|{d}'] = dict(E=e.tolist(), cv=float(e.std(ddof=1) / e.mean()), rougeL=[x['rougeL'] for x in v])
json.dump(S, open(f'{GC_ROOT}/figures/out/kv_summary_{args.tag}.json', 'w'), indent=1)

TRAIN_ONCE = ['anc_ctrlmatch', 'anc_tgt50', 'anc_tgt70', 'anc_ctrl80', 'anc_tgt85', 'anc_ctrl90', 'anc_tgt95', 'anc_tgt98']
GC = ['lite_gcT05', 'lite_gc', 'lite_gcT098', 'lite_gcT0995', 'lite_gcT0997']
LCTRL = ['lite_tgt50', 'lite_tgt70', 'lite_ctrl80', 'lite_ctrl90']
TRAIN_ONCE16 = ['anc16_ctrl80', 'anc16_ctrl90']
SINGLE = [('lite_full', 'Java fine-tuned, full', '#2e75b6', 's'), ('anc_full', 'Anchored, full', '#1e8449', 'o'),
          ('base16_full', 'Pre-trained, fp16', '#7d3c98', 'D'), ('base8_full', 'Pre-trained, int8', '#a569bd', 'd'),
          ('opt13_full', 'OPT-1.3B, full', '#d35400', 'v'), ('opt350_full', 'OPT-350M, full', '#e59866', 'v'),
          ('lite_fix3', 'Java fine-tuned, fixed exit 3', '#5d6d7e', 'x'), ('lite_fix15', 'Java fine-tuned, fixed exit 15', '#5d6d7e', '+'),
          ('anc_fix7', 'Anchored, fixed exit 7', '#117a65', 'x'), ('anc_fix15', 'Anchored, fixed exit 15', '#117a65', '+'),
          ('anc16_full', 'Anchored, fp16', '#45b39d', 'o')]
fig, axs = plt.subplots(2, 4, figsize=(16, 8))
for ax, dom in zip(axs.flat, L):
    if get('base_full', dom) is None:
        ax.set_visible(False); continue
    for series, col, mk, lab in [(GC, '#2e75b6', 's', 'GREEN-CODE agent (T swept)'), (TRAIN_ONCE, '#1e8449', 'o', 'Train-once (target swept)'),
                                 (LCTRL, '#9dc3e6', '^', 'Controller on Java fine-tuned backbone'),
                                 (TRAIN_ONCE16, '#45b39d', 'P', 'Train-once in fp16')]:
        pts = sorted([S['cells'][f'{c}|{dom}'] for c in series if f'{c}|{dom}' in S['cells']], key=lambda p: p['saving'])
        if pts:
            ax.plot([p['saving'] * 100 for p in pts], [p['rougeL'] for p in pts], marker=mk, color=col, lw=1.6, ms=4.5, label=lab)
    for c, lab, col, mk in SINGLE:
        p = S['cells'].get(f'{c}|{dom}')
        if p:
            ax.scatter([p['saving'] * 100], [p['rougeL']], marker=mk, color=col, s=36, zorder=4, label=lab)
    b = get('base_full', dom)
    ax.scatter([0], [b['rougeL']], marker='*', s=170, color='#c0392b', zorder=5, label='Pre-trained OPT-2.7B, full (fp32)')
    ax.axhline(b['rougeL'], color='#c0392b', lw=0.8, ls=':')
    ax.set_title(NAME[dom], fontsize=11); ax.set_xlabel('GPU energy saved vs pre-trained full model [%]'); ax.set_ylabel('RougeL')
ax = axs.flat[-1]; ax.axis('off')
hs, ls = {}, {}
for a in axs.flat[:-1]:
    for h, l in zip(*a.get_legend_handles_labels()):
        hs.setdefault(l, h)
ax.legend(list(hs.values()), list(hs.keys()), loc='center', frameon=False, fontsize=8.5)
fig.tight_layout(); fig.savefig(f'{FIG}/kv_tradeoff_curves.png', dpi=200, bbox_inches='tight'); plt.close(fig)

cols = ['base_full', 'base16_full', 'base8_full', 'opt13_full', 'opt350_full', 'lite_full', 'anc_full', 'lite_gc', 'lite_fix3',
        'anc_ctrl80', 'anc_ctrl90', 'anc_tgt95', 'anc16_ctrl90']
for c in cols:
    row = [S['cells'].get(f'{c}|{d}') for d in L]
    if any(row):
        print(c.ljust(14), ' | '.join('   --        ' if r is None else f"{r['rougeL']:.3f}@{r.get('saving', 0) * 100:+4.0f}%" for r in row))
print('summary written', len(S['cells']), 'cells')
