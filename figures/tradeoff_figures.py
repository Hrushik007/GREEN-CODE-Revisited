#!/usr/bin/env python3
import os as _gc_os
GC_ROOT = _gc_os.environ.get('GC_ROOT') or _gc_os.path.abspath(_gc_os.path.join(_gc_os.path.dirname(_gc_os.path.abspath(__file__)), '..'))
import json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

GEN = f'{GC_ROOT}/rq3_train_once/out/gen/main'
OUT = f'{GC_ROOT}/figures/out'
L = ['java_xglue', 'java_csn', 'javascript_csn', 'go_csn', 'python_csn', 'php_csn', 'ruby_csn']
NAME = {'java_xglue': 'Java (CodeXGLUE)', 'java_csn': 'Java (CSN)', 'javascript_csn': 'JavaScript', 'go_csn': 'Go',
        'python_csn': 'Python*', 'php_csn': 'PHP*', 'ruby_csn': 'Ruby*'}
TRAIN_ONCE = [('anc_ctrlmatch', 'match'), ('anc_tgt50', '0.50'), ('anc_tgt60', '0.60'), ('anc_tgt70', '0.70'),
        ('anc_ctrl80', '0.80'), ('anc_tgt85', '0.85'), ('anc_ctrl90', '0.90'), ('anc_tgt95', '0.95'),
        ('anc_tgt98', '0.98'), ('anc_full', 'full')]
GC = [('lite_gcT05', '0.5'), ('lite_gc', '0.9'), ('lite_gcT095', '0.95'), ('lite_gcT098', '0.98'),
      ('lite_gcT099', '0.99'), ('lite_gcT0995', '0.995'), ('lite_gcT0997', '0.997'), ('lite_full', 'full')]
plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 10, 'axes.grid': True, 'grid.linestyle': '--',
                     'grid.alpha': 0.45, 'axes.axisbelow': True, 'axes.spines.top': False, 'axes.spines.right': False})


def get(cfg, dom):
    f = f'{GEN}/{cfg}__{dom}.json'
    if not os.path.exists(f):
        return None
    r = json.load(open(f)); m = r['metrics']
    return dict(rougeL=m['rougeL'], bleu=m['bleu'], chrf=m['chrf'], codebleu=m.get('codebleu'), E=m['total_energy'] / r['n'],
                t=m['total_time'] / r['n'], layers=m['mean_layers_run'], n=r['n'])


nums = {'curves': {}, 'fixed': {}}
fig, axs = plt.subplots(2, 4, figsize=(15, 7.2))
for ax, dom in zip(axs.flat, L):
    base = get('base_full', dom)
    nums['curves'][dom] = {'base_full': base}
    for series, col, mk, lab in [(GC, '#2e75b6', 's', 'GREEN-CODE agent (T swept)'), (TRAIN_ONCE, '#1e8449', 'o', 'Train-once (target swept)')]:
        pts = []
        for cfg, tag in series:
            g = get(cfg, dom)
            if g is None:
                continue
            g['saving'] = 1 - g['E'] / base['E']; g['tag'] = tag
            nums['curves'][dom][cfg] = g
            pts.append(g)
        pts.sort(key=lambda p: p['saving'])
        sw = [p for p in pts if p['tag'] != 'full']; fu = [p for p in pts if p['tag'] == 'full']
        ax.plot([p['saving'] * 100 for p in sw], [p['rougeL'] for p in sw], marker=mk, color=col, lw=1.8, ms=5, label=lab)
        if fu and sw:
            ax.plot([fu[0]['saving'] * 100, sw[0]['saving'] * 100], [fu[0]['rougeL'], sw[0]['rougeL']], color=col, lw=1.0, ls='--')
            ax.plot([fu[0]['saving'] * 100], [fu[0]['rougeL']], marker=mk, color=col, ms=5, mfc='white')
        for p in pts:
            if p['tag'] in ('0.9', '0.90', 'full'):
                ax.annotate(p['tag'] if p['tag'] != 'full' else 'full', (p['saving'] * 100, p['rougeL']), fontsize=7,
                            xytext=(4, 3), textcoords='offset points', color=col)
    ax.scatter([0], [base['rougeL']], marker='*', s=160, color='#c0392b', zorder=5, label='Pre-trained OPT, full model')
    ax.axhline(base['rougeL'], color='#c0392b', lw=0.8, ls=':')
    ax.set_title(NAME[dom], fontsize=11)
    ax.set_xlabel('GPU energy saved vs pre-trained full model [%]'); ax.set_ylabel('RougeL')
    ax.set_xlim(-10, 95)
ax = axs.flat[-1]; ax.axis('off')
h, lab = axs.flat[0].get_legend_handles_labels()
ax.legend(h, lab, loc='center', frameon=False, fontsize=10)
fig.tight_layout(); fig.savefig(f'{OUT}/fig_tradeoff_curves.png', dpi=200, bbox_inches='tight'); plt.close(fig)

lay, rows = [], []
for l in [3, 5, 7, 9, 11, 13, 15, 19, 23, 27, 32]:
    g = get('lite_full' if l == 32 else f'lite_fix{l}', 'java_xglue')
    if g is not None:
        lay.append(l); rows.append(g); nums['fixed'][l] = g
if len(rows) >= 2:
    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    for key, lab, col in [('codebleu', 'CodeBLEU', '#1f4e79'), ('rougeL', 'RougeL', '#2e75b6'), ('bleu', 'BLEU', '#9dc3e6')]:
        axs[0].plot(lay, [r[key] for r in rows], marker='o', lw=2, color=col, label=lab)
    axs[0].set(title='(a) Quality', xlabel='Exit layer', ylabel='Score'); axs[0].legend(frameon=False)
    axs[1].plot(lay, [r['E'] for r in rows], marker='s', lw=2, color='#c0392b')
    axs[1].set(title='(b) Energy', xlabel='Exit layer', ylabel='GPU energy per sample [J]')
    axs[2].plot(lay, [r['t'] for r in rows], marker='^', lw=2, color='#7d3c98')
    axs[2].set(title='(c) Latency', xlabel='Exit layer', ylabel='Time per sample [s]')
    for ax in axs:
        ax.set_xticks(lay); ax.set_xticklabels([str(l) if l != 32 else '32\n(full)' for l in lay], fontsize=8.5)
    fig.tight_layout(); fig.savefig(f'{OUT}/p1_fixed_exit_layers.png', dpi=200, bbox_inches='tight'); plt.close(fig)
    if len(rows) > 2:
        x = np.array([l + 1 if l != 32 else 32 for l in lay]); y = np.array([r['E'] for r in rows])
        nums['fixed_slope_J_per_layer'] = float(np.polyfit(x, y, 1)[0])

json.dump(nums, open(f'{GC_ROOT}/figures/out/tradeoff_numbers.json', 'w'), indent=1, default=float)
for dom in L:
    c = nums['curves'][dom]
    print(NAME[dom].ljust(17), ' | '.join(f"{k.replace('anc_', '').replace('lite_', '')}:{v['rougeL']:.3f}@{v.get('saving', 0) * 100:.0f}%"
                                         for k, v in c.items() if k != 'base_full'))
print('fixed:', {l: (round(r['rougeL'], 3), round(r['E'], 1)) for l, r in nums['fixed'].items()}, nums.get('fixed_slope_J_per_layer'))

SYS = {'base_full': ('Pre-trained OPT, full model', '#f1a88f'), 'lite_full': ('Java fine-tuned, full model', '#c0392b'),
       'lite_gc': ('GREEN-CODE agent (T=0.9)', '#2e75b6'), 'lite_ctrl90': ('Java fine-tuned + controller', '#9dc3e6'),
       'anc_ctrl90': ('Train-once, θ@0.90', '#1e8449')}
cfgs = ['base_full', 'lite_full', 'lite_gc', 'anc_ctrl90']
fig, axs = plt.subplots(2, 1, figsize=(13, 7.4), sharex=True)
w = 0.2
for i, c in enumerate(cfgs):
    r = [get(c, d)['rougeL'] for d in L]
    e = [get(c, d)['E'] for d in L]
    x = np.arange(len(L)) + (i - 1.5) * w
    axs[0].bar(x, r, w, color=SYS[c][1], edgecolor='white', label=SYS[c][0])
    axs[1].bar(x, e, w, color=SYS[c][1], edgecolor='white')
    if c == 'anc_ctrl90':
        for k, d in enumerate(L):
            axs[0].text(x[k], r[k] + 0.006, f"{r[k] / get('base_full', d)['rougeL']:.2f}×", ha='center', fontsize=8, color='#145a32')
axs[0].set_ylabel('RougeL'); axs[0].legend(frameon=False, ncol=4, fontsize=9)
axs[0].set_title('(a) Output quality (label: RougeL of the train-once system ÷ pre-trained full model)')
axs[1].set_ylabel('GPU energy per sample [J]'); axs[1].set_title('(b) Energy per generation (15 tokens, no KV cache)')
axs[1].set_xticks(range(len(L))); axs[1].set_xticklabels([NAME[d] for d in L])
for ax in axs:
    ax.axvspan(3.5, 6.5, color='#f3f3f3', zorder=0)
axs[1].text(5, axs[1].get_ylim()[1] * 0.92, 'held-out languages (*)', ha='center', fontsize=9, color='#555')
fig.tight_layout(); fig.savefig(f'{OUT}/p7_all_languages.png', dpi=200); plt.close(fig)

groups = [('JavaScript + Go', ['javascript_csn', 'go_csn']), ('Python + PHP + Ruby (held-out)', ['python_csn', 'php_csn', 'ruby_csn'])]
steps = [('base_full', 'Pre-trained OPT\nfull model'), ('lite_full', 'Java fine-tuned\nfull model'),
         ('lite_gc', 'GREEN-CODE agent\n(zero-shot)'), ('lite_ctrl90', '+ language-agnostic\ncontroller'),
         ('anc_ctrl90', '+ anchored multi-exit\nbackbone (train-once)')]
fig, axs = plt.subplots(1, 2, figsize=(15, 4.8), sharey=True)
for ax, (gname, ds) in zip(axs, groups):
    for i, (c, lab) in enumerate(steps):
        rl = np.mean([get(c, d)['rougeL'] for d in ds])
        sv = np.mean([1 - get(c, d)['E'] / get('base_full', d)['E'] for d in ds]) * 100
        ax.bar(i, rl, 0.6, color=SYS[c][1], edgecolor='white')
        ax.text(i, rl + 0.004, f'{rl:.3f}\n{sv:+.0f}% energy saved' if c != 'base_full' else f'{rl:.3f}\nreference', ha='center', va='bottom', fontsize=8.5)
    ax.set_xticks(range(len(steps))); ax.set_xticklabels([s[1] for s in steps], fontsize=8.5)
    ax.set_title(gname); ax.set_ylim(0, 0.29)
axs[0].set_ylabel('Mean RougeL')
fig.tight_layout(); fig.savefig(f'{OUT}/p8_component_ladder.png', dpi=200, bbox_inches='tight'); plt.close(fig)
print('figures written')
