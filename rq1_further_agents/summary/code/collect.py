#!/usr/bin/env python3
import os as _gc_os
GC_ROOT = _gc_os.environ.get('GC_ROOT') or _gc_os.path.abspath(_gc_os.path.join(_gc_os.path.dirname(_gc_os.path.abspath(__file__)), '../../..'))
import glob, json, os

AGENTS_ROOT = f'{GC_ROOT}/rq1_further_agents'
out = {}


def scal(d):
    return {k: v for k, v in d.items() if isinstance(v, (int, float))}


for f in glob.glob(f'{AGENTS_ROOT}/out/gen/*/*.json') + glob.glob(f'{AGENTS_ROOT}/out/qwen/xglue*/*.json') + glob.glob(f'{AGENTS_ROOT}/out/fp32_low_bits/*_*.json'):
    if f.endswith('weight_stats.json'):
        continue
    d = json.load(open(f))
    grp = f.split('/')[-2]
    cfg, dom = os.path.basename(f)[:-5].split('__') if '__' in f else (os.path.basename(f)[:-5], 'java_xglue')
    m = d['metrics']
    out[f'{grp}/{cfg}/{dom}'] = dict(rougeL=m['rougeL'], bleu=m['bleu'], chrf=m.get('chrf'), codebleu=m.get('codebleu'),
                                    E=m['total_energy'], n=d['n'], layers=m['mean_layers_run'],
                                    J_per_sample=m['total_energy'] / d['n'], tokens=sum(d['n_new']),
                                    J_per_token=m['total_energy'] / sum(d['n_new']))
for f in glob.glob(f'{AGENTS_ROOT}/out/qwen/single/*.json') + glob.glob(f'{AGENTS_ROOT}/out/qwen/partial*/*.json'):
    d = json.load(open(f))
    grp = f.split('/')[-2]
    cfg, lang = os.path.basename(f)[:-5].split('__')
    r = scal(d); r.update(scal(d['metrics']))
    out[f'qwen_{grp}/{cfg}/{lang}'] = r
out['fp32_low_bits/weight_stats'] = json.load(open(f'{AGENTS_ROOT}/out/fp32_low_bits/weight_stats.json'))
os.makedirs(f'{AGENTS_ROOT}/summary/data', exist_ok=True)
json.dump(out, open(f'{AGENTS_ROOT}/summary/data/numbers.json', 'w'), indent=0, sort_keys=True)
print(len(out), 'entries')
