#!/usr/bin/env python3
import glob, json, os, sys
import numpy as np
from common import EVAL_DOMAINS, HELDOUT, ROOT

TAG = sys.argv[1] if len(sys.argv) > 1 else 'main'
D = f'{ROOT}/out/gen/{TAG}'
B = 2000
rng = np.random.default_rng(0)
runs = {}
for f in glob.glob(f'{D}/*__*.json'):
    cfg, dom = os.path.basename(f)[:-5].split('__')
    runs[(cfg, dom)] = json.load(open(f))
configs = sorted({c for c, _ in runs})
IDX = {d: rng.integers(0, runs[next(k for k in runs if k[1] == d)]['n'], (B, runs[next(k for k in runs if k[1] == d)]['n']))
       for d in {d for _, d in runs}}


def per(r):
    return np.array(r['metrics']['rougeL_per_sample']), np.array(r['energy'])


summary = {'configs': configs, 'cells': {}, 'pairs': {}}
for (cfg, dom), r in runs.items():
    rl, en = per(r)
    bs = rl[IDX[dom]].mean(1)
    m = r['metrics']
    cell = dict(rougeL=m['rougeL'], rougeL_ps_mean=float(rl.mean()), rougeL_ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                bleu=m['bleu'], codebleu=m['codebleu'], chrf=m['chrf'], energy=m['total_energy'],
                time=m['total_time'], mean_layers=m['mean_layers_run'], throughput=m['throughput'])
    for ref in ('lite_full', 'base_full'):
        if (ref, dom) in runs:
            _, e0 = per(runs[(ref, dom)])
            cell[f'saving_vs_{ref}'] = float(1 - en.sum() / e0.sum())
            rs = 1 - en[IDX[dom]].sum(1) / e0[IDX[dom]].sum(1)
            cell[f'saving_vs_{ref}_ci'] = [float(np.percentile(rs, 2.5)), float(np.percentile(rs, 97.5))]
            cell[f'rougeL_retained_vs_{ref}'] = float(m['rougeL'] / runs[(ref, dom)]['metrics']['rougeL'])
    summary['cells'][f'{cfg}|{dom}'] = cell

PAIRS = [('anc_ctrl90', 'gc'), ('lens_ctrl90', 'gc'), ('lite_ctrl90', 'gc'), ('anc_ctrl90', 'lite_full'),
         ('lens_ctrl90', 'lite_full'), ('anc_ctrl80', 'gc'), ('anc_ctrl90', 'lite_ctrl90'), ('anc_ppofeat', 'gc'),
         ('anc_ctrl90', 'anc_conf90'), ('lens_ctrl90', 'lens_conf90'), ('anc_ctrl90', 'base_full'),
         ('anc_ctrl80', 'base_full'), ('anc_full', 'base_full'), ('lite_gc', 'base_full')]
for a, b in PAIRS:
    a_ = a if a in configs else None
    b_ = 'lite_gc' if b == 'gc' else b
    if a_ is None or b_ not in configs:
        continue
    for dom in EVAL_DOMAINS:
        if (a_, dom) not in runs or (b_, dom) not in runs:
            continue
        ra, ea = per(runs[(a_, dom)]); rb, eb = per(runs[(b_, dom)])
        diff = ra[IDX[dom]].mean(1) - rb[IDX[dom]].mean(1)
        summary['pairs'][f'{a_} vs {b_}|{dom}'] = dict(
            d_rougeL=float(ra.mean() - rb.mean()), ci=[float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))],
            p_two_sided=float(min(1, 2 * min((diff <= 0).mean(), (diff >= 0).mean()))),
            energy_ratio=float(ea.sum() / eb.sum()))


def macro(cfg, doms, key):
    v = [summary['cells'][f'{cfg}|{d}'][key] for d in doms if f'{cfg}|{d}' in summary['cells'] and key in summary['cells'][f'{cfg}|{d}']]
    return float(np.mean(v)) if len(v) == len(doms) else float('nan')


DEV = ['javascript_csn', 'go_csn']
summary['macro'] = {cfg: {grp: {k: macro(cfg, doms, k) for k in ('rougeL', 'codebleu', 'saving_vs_lite_full', 'saving_vs_base_full',
                                                                    'rougeL_retained_vs_lite_full', 'mean_layers')}
                          for grp, doms in [('java_csn', ['java_csn']), ('dev_js_go', DEV), ('heldout_py_php_rb', HELDOUT)]}
                    for cfg in configs}
json.dump(summary, open(f'{ROOT}/out/gen_summary_{TAG}.json', 'w'), indent=1)

doms = [d for d in EVAL_DOMAINS if any((c, d) in runs for c in configs)]
print('| config | ' + ' | '.join(doms) + ' |'); print('|---' * (len(doms) + 1) + '|')
for cfg in configs:
    row = []
    for d in doms:
        c = summary['cells'].get(f'{cfg}|{d}')
        row.append('' if c is None else f"{c['rougeL']:.3f} ({c.get('saving_vs_lite_full', float('nan')) * 100:.0f}%)")
    print(f'| {cfg} | ' + ' | '.join(row) + ' |')
print('\nRougeL (energy saving vs OPT-Java full). Paired tests:')
for k, v in summary['pairs'].items():
    print(f"  {k:45s} dRougeL={v['d_rougeL']:+.4f} CI[{v['ci'][0]:+.4f},{v['ci'][1]:+.4f}] p={v['p_two_sided']:.4f} E-ratio={v['energy_ratio']:.2f}")
print('\nMacro averages:')
for cfg in configs:
    print(cfg, {g: {k: round(x, 3) for k, x in v.items()} for g, v in summary['macro'][cfg].items()})
