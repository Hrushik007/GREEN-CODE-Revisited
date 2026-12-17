#!/usr/bin/env python3
import os as _gc_os
GC_ROOT = _gc_os.environ.get('GC_ROOT') or _gc_os.path.abspath(_gc_os.path.join(_gc_os.path.dirname(_gc_os.path.abspath(__file__)), '../..'))
import json, os
import numpy as np

KV_ROOT = f'{GC_ROOT}/rq4_kv_cache'
T = f'{KV_ROOT}/tables'; os.makedirs(T, exist_ok=True)
S = json.load(open(f'{KV_ROOT}/out/kv_summary_kv.json'))
C = S['cells']
L = ['java_xglue', 'java_csn', 'javascript_csn', 'go_csn', 'python_csn', 'php_csn', 'ruby_csn']
NEW = ['javascript_csn', 'go_csn', 'python_csn', 'php_csn', 'ruby_csn']
HEAD = r'\textbf{System} & \textbf{Java} & \textbf{Java (CSN)} & \textbf{JavaScript} & \textbf{Go} & \textbf{Python*} & \textbf{PHP*} & \textbf{Ruby*} \\'


def pct(x):
    v = round(x * 100)
    return f'$-${-v}\\,\\%' if v < 0 else f'{v}\\,\\%'


def sgn(x, nd=3):
    return (f'+{x:.{nd}f}' if x >= 0 else f'$-${-x:.{nd}f}')


def write(name, s):
    open(f'{T}/{name}.tex', 'w').write(s); print('wrote', name)


ROWS = [('base_full', 'Pre-trained OPT-2.7B, fp32 (reference)'), ('base16_full', 'Pre-trained, fp16'),
        ('base8_full', 'Pre-trained, int8~\\cite{llmint8}'), ('opt13_full', 'OPT-1.3B, fp32'), ('opt350_full', 'OPT-350M, fp32'),
        None,
        ('lite_full', 'Java fine-tuned, full'), ('lite_gc', 'GREEN-CODE agent, $T=0.9$'), ('lite_fix3', 'Java fine-tuned, exit 3'),
        None,
        ('anc_full', 'Anchored, full'), ('anc_tgt95', 'Train-once, $\\theta_{0.95}$'), ('anc_ctrl90', 'Train-once, $\\theta_{0.9}$'),
        ('anc_ctrl80', 'Train-once, $\\theta_{0.8}$'), ('anc16_full', 'Anchored, fp16'), ('anc16_ctrl90', 'Train-once in fp16, $\\theta_{0.9}$')]
s = [r'\begin{tabular}{lccccccc}', r'\toprule', HEAD, r'\midrule']
for r in ROWS:
    if r is None:
        s.append(r'\midrule'); continue
    c, lab = r
    s.append(lab + ' & ' + ' & '.join(f"{C[f'{c}|{d}']['rougeL']:.3f} / {pct(C[f'{c}|{d}']['saving'])}" for d in L) + r' \\')
s += [r'\bottomrule', r'\end{tabular}']
write('kv_main', '\n'.join(s) + '\n')

LAT = [('base_full', 'Pre-trained, fp32'), ('base16_full', 'Pre-trained, fp16'), ('base8_full', 'Pre-trained, int8'),
       ('opt13_full', 'OPT-1.3B'), ('opt350_full', 'OPT-350M'), ('lite_gc', 'GREEN-CODE agent'), ('anc_ctrl90', 'Train-once, $\\theta_{0.9}$'),
       ('anc_ctrl90a', 'Train-once, lagged checks'), ('anc16_ctrl90', 'Train-once in fp16')]
s = [r'\begin{tabular}{lcccc}', r'\toprule',
     r'\textbf{System} & \textbf{Layers} & \textbf{ms/token} & \textbf{J/sample} & \textbf{$S$} \\', r'\midrule']
for c, lab in LAT:
    v = [C[f'{c}|{d}'] for d in L]
    s.append(f"{lab} & {np.mean([x['layers'] for x in v]):.1f} & {np.mean([x['ms_tok'] for x in v]):.1f} & "
             f"{np.mean([x['E'] for x in v]):.1f} & {pct(np.mean([x['saving'] for x in v]))}" + r' \\')
s += [r'\bottomrule', r'\end{tabular}']
write('kv_latency', '\n'.join(s) + '\n')

P = S['pairs']
COMP = [('anc_ctrl90 vs lite_gc', 'agent'), ('anc_ctrl90 vs lite_full', 'Java ft. full'), ('anc_ctrl90 vs base_full', 'pre-trained'),
        ('anc_ctrl90 vs opt13_full', 'OPT-1.3B')]
s = [r'\begin{tabular}{lcccc}', r'\toprule', r'\textbf{Lang.} & ' + ' & '.join(f'\\textbf{{vs {b}}}' for _, b in COMP) + r' \\', r'\midrule']
NAME = {'javascript_csn': 'JavaScript', 'go_csn': 'Go', 'python_csn': 'Python*', 'php_csn': 'PHP*', 'ruby_csn': 'Ruby*'}
for d in NEW:
    cells = []
    for k, _ in COMP:
        p = P[f'{k}|{d}']
        cells.append(f"{sgn(p['d'])} [{sgn(p['ci'][0])}, {sgn(p['ci'][1])}]")
    s.append(NAME[d] + ' & ' + ' & '.join(cells) + r' \\')
s += [r'\bottomrule', r'\end{tabular}']
write('kv_sig', '\n'.join(s) + '\n')

MET = [('base_full', 'Pre-trained, fp32'), ('base16_full', 'Pre-trained, fp16'), ('opt13_full', 'OPT-1.3B'),
       ('lite_gc', 'GREEN-CODE agent'), ('anc_ctrl90', 'Train-once, $\\theta_{0.9}$'), ('anc16_ctrl90', 'Train-once in fp16')]
s = [r'\begin{tabular}{lccccccc}', r'\toprule', HEAD, r'\midrule']
for m, lab, f in [('bleu', 'BLEU', '{:.3f}'), ('chrf', 'chrF', '{:.1f}'), ('codebleu', 'CodeBLEU', '{:.3f}')]:
    s.append(f'\\multicolumn{{8}}{{l}}{{\\textit{{{lab}}}}} \\\\')
    for c, name in MET:
        s.append(name + ' & ' + ' & '.join('--' if (m == 'codebleu' and d == 'php_csn') else f.format(C[f'{c}|{d}'][m]) for d in L) + r' \\')
s += [r'\bottomrule', r'\end{tabular}']
write('kv_metrics', '\n'.join(s) + '\n')

rob = {}
for t in ['90', '80']:
    sd_r = [np.std(S['seeds'][f'ctrl{t}|{d}']['rougeL'], ddof=1) for d in L]
    sd_s = [np.std(S['seeds'][f'ctrl{t}|{d}']['saving'], ddof=1) for d in L]
    rob[f'ctrl{t}'] = dict(max_sd_rougeL=float(max(sd_r)), max_sd_saving_pts=float(100 * max(sd_s)))
rob['repeat_cv_max_pct'] = float(100 * max(v['cv'] for v in S['repeats'].values()))
rob['repeat_cv_range_pct'] = [float(100 * min(v['cv'] for v in S['repeats'].values())), rob['repeat_cv_max_pct']]
json.dump(rob, open(f'{T}/robustness.json', 'w'), indent=1); print(rob)

qf = f'{GC_ROOT}/rq5_qwen/out/passk_summary.json'
if os.path.exists(qf):
    Q = json.load(open(qf))
    QR = [('qbase_full', '1.5B, full (ref.)'), ('qsmall_full', '0.5B, full'),
          ('qanc_full', 'Anchored, full'), ('qanc_ctrl98', 'Train-once, $\\theta_{0.98}$'), ('qanc_ctrl95', 'Train-once, $\\theta_{0.95}$'),
          ('qanc_ctrl90', 'Train-once, $\\theta_{0.9}$'), ('qanc_ctrl80', 'Train-once, $\\theta_{0.8}$'), ('qanc_fix18', 'Anchored, exit 18'),
          ('qanc_fix13', 'Anchored, exit 13')]
    s = [r'\begin{tabular}{lcccccc}', r'\toprule',
         r' & \multicolumn{3}{c}{\textbf{HumanEval}} & \multicolumn{3}{c}{\textbf{MBPP}} \\', r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}',
         r'\textbf{System} & \textbf{pass@1} & \textbf{J/prob.} & \textbf{$S_{\mathrm{tok}}$} & \textbf{pass@1} & \textbf{J/prob.} & \textbf{$S_{\mathrm{tok}}$} \\',
         r'\midrule']
    for c, lab in QR:
        cells = []
        for b in ['humaneval', 'mbpp']:
            e = Q.get(f'{c}|{b}')
            cells += ['--'] * 3 if e is None else [f"{100 * e['pass1']:.1f}", f"{e['E_per_problem']:.0f}", pct(e.get('saving_token', 0))]
        s.append(lab + ' & ' + ' & '.join(cells) + r' \\')
    s += [r'\bottomrule', r'\end{tabular}']
    write('qwen_passk', '\n'.join(s) + '\n')

if os.path.exists(qf):
    Q = json.load(open(qf))
    ML = [('qbase_full', '1.5B, full (ref.)'), ('qsmall_full', '0.5B, full'), ('qanc_full', 'Anchored, full'),
          ('qanc_ctrl98', 'Train-once, $\\theta_{0.98}$'), ('qanc_ctrl90', 'Train-once, $\\theta_{0.9}$')]
    B = [('humaneval', 'Python'), ('humaneval_js', 'JavaScript'), ('humaneval_java', 'Java')]
    if any(f'qbase_full|{b}' in Q for b, _ in B[1:]):
        s = [r'\begin{tabular}{lccc}', r'\toprule', r'\textbf{System} & ' + ' & '.join(f'\\textbf{{{n}}}' for _, n in B) + r' \\', r'\midrule']
        for c, lab in ML:
            s.append(lab + ' & ' + ' & '.join('--' if f'{c}|{b}' not in Q else
                                              f"{100 * Q[f'{c}|{b}']['pass1']:.1f}" for b, _ in B) + r' \\')
        s += [r'\bottomrule', r'\end{tabular}']
        write('qwen_multi', '\n'.join(s) + '\n')
