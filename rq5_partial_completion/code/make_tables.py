#!/usr/bin/env python3
import os as _gc_os
GC_ROOT = _gc_os.environ.get('GC_ROOT') or _gc_os.path.abspath(_gc_os.path.join(_gc_os.path.dirname(_gc_os.path.abspath(__file__)), '../..'))
import json, os

PARTIAL_ROOT = f'{GC_ROOT}/rq5_partial_completion'
T = f'{PARTIAL_ROOT}/tables'; os.makedirs(T, exist_ok=True)
S = json.load(open(f'{PARTIAL_ROOT}/out/partial_summary.json'))
LANGS = [('python', 'Python'), ('js', 'JavaScript'), ('java', 'Java')]
QWEN = [('qbase_full', '1.5B, full (ref.)'), ('qsmall_full', '0.5B, full'), ('qanc_full', 'Anchored, full'),
        ('qanc_ctrl98', 'Train-once, $\\theta_{0.98}$'), ('qanc_ctrl95', 'Train-once, $\\theta_{0.95}$'), ('qanc_ctrl90', 'Train-once, $\\theta_{0.9}$'),
        ('qanc_ctrl80', 'Train-once, $\\theta_{0.8}$'), ('qanc_fix18', 'Anchored, exit 18'), ('qanc_fix13', 'Anchored, exit 13')]
OPT = [('base_full', 'Pre-trained, fp32 (ref.)'), ('base16_full', 'Pre-trained, fp16'), ('base8_full', 'Pre-trained, int8'),
       ('opt13_full', 'OPT-1.3B'), ('opt350_full', 'OPT-350M'), ('lite_full', 'Java fine-tuned, full'),
       ('lite_gc', 'GREEN-CODE agent'), ('lite_fix3', 'Java fine-tuned, exit 3'), ('anc_full', 'Anchored, full'),
       ('anc_tgt95', 'Train-once, $\\theta_{0.95}$'), ('anc_ctrl90', 'Train-once, $\\theta_{0.9}$'), ('anc_ctrl80', 'Train-once, $\\theta_{0.8}$'),
       ('anc16_full', 'Anchored, fp16'), ('anc16_ctrl90', 'Train-once in fp16, $\\theta_{0.9}$')]


def write(name, s):
    open(f'{T}/{name}.tex', 'w').write(s); print('wrote', name)


def pct(x):
    v = round(x * 100)
    return f'$-${-v}' if v < 0 else f'{v}'


def star(e):
    v = e.get('vs_ref')
    return '$^{\\dagger}$' if v and v['mcnemar_p'] < 0.05 else ''


def main_table(rows, name, skey='saving_item', shead='$S$'):
    s = [r'\begin{tabular}{l' + 'cccc' * 3 + '}', r'\toprule',
         ' & ' + ' & '.join(f'\\multicolumn{{4}}{{c}}{{\\textbf{{{n}}}}}' for _, n in LANGS) + r' \\',
         ''.join(f'\\cmidrule(lr){{{2 + 4 * i}-{5 + 4 * i}}}' for i in range(3)),
         r'\textbf{System}' + (r' & \textbf{p@1} & \textbf{RL} & \textbf{ES} & \textbf{' + shead + '}') * 3 + r' \\', r'\midrule']
    for c, lab in rows:
        if not any(f'{c}|{l}' in S for l, _ in LANGS):
            continue
        cells = []
        for l, _ in LANGS:
            e = S.get(f'{c}|{l}')
            cells += ['--'] * 4 if e is None else [f"{100 * e['pass1']:.1f}{star(e)}", f"{e['rougeL']:.3f}", f"{e['es']:.2f}",
                                                    pct(e.get(skey, 0))]
        s.append(lab + ' & ' + ' & '.join(cells) + r' \\')
    s += [r'\bottomrule', r'\end{tabular}']
    write(name, '\n'.join(s) + '\n')


main_table(QWEN, 'partial_qwen')
main_table(OPT, 'partial_opt', 'saving_tok', '$S_{\\mathrm{tok}}$')

SEL = [('qwen', 'qbase_full', 'Qwen 1.5B, full'), ('qwen', 'qanc_full', 'Qwen anchored, full'), ('qwen', 'qanc_ctrl98', 'Qwen train-once, $\\theta_{0.98}$'),
       ('qwen', 'qanc_ctrl90', 'Qwen train-once, $\\theta_{0.9}$'), (None, None, None),
       ('opt', 'base_full', 'OPT pre-trained, fp32'), ('opt', 'opt13_full', 'OPT-1.3B'), ('opt', 'lite_gc', 'GREEN-CODE agent'),
       ('opt', 'anc_full', 'OPT anchored, full'), ('opt', 'anc_ctrl90', 'OPT train-once, $\\theta_{0.9}$')]
s = [r'\begin{tabular}{l' + 'cccc' * 3 + '}', r'\toprule',
     ' & ' + ' & '.join(f'\\multicolumn{{4}}{{c}}{{\\textbf{{{n}}}}}' for _, n in LANGS) + r' \\',
     ''.join(f'\\cmidrule(lr){{{2 + 4 * i}-{5 + 4 * i}}}' for i in range(3)),
     r'\textbf{System}' + r' & \textbf{BLEU} & \textbf{chrF} & \textbf{CB} & \textbf{EM}' * 3 + r' \\', r'\midrule']
for fam, c, lab in SEL:
    if fam is None:
        s.append(r'\midrule'); continue
    if not any(f'{c}|{l}' in S for l, _ in LANGS):
        continue
    cells = []
    for l, _ in LANGS:
        e = S.get(f'{c}|{l}')
        cells += ['--'] * 4 if e is None else [f"{e['bleu']:.3f}", f"{e['chrf']:.1f}", f"{e['codebleu']:.3f}", f"{100 * e['em']:.1f}"]
    s.append(lab + ' & ' + ' & '.join(cells) + r' \\')
s += [r'\bottomrule', r'\end{tabular}']
write('partial_metrics', '\n'.join(s) + '\n')

Q = json.load(open(f'{GC_ROOT}/rq5_qwen/out/passk_summary.json'))
FB = [('humaneval', 'Python'), ('humaneval_js', 'JavaScript'), ('humaneval_java', 'Java')]
FR = [('qbase_full', '1.5B, full (ref.)'), ('qsmall_full', '0.5B, full'), ('qanc_full', 'Anchored, full'),
      ('qanc_ctrl98', 'Train-once, $\\theta_{0.98}$'), ('qanc_ctrl90', 'Train-once, $\\theta_{0.9}$')]
s = [r'\begin{tabular}{l' + 'cc' * 3 + '}', r'\toprule',
     ' & ' + ' & '.join(f'\\multicolumn{{2}}{{c}}{{\\textbf{{{n}}}}}' for _, n in FB) + r' \\',
     ''.join(f'\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}' for i in range(3)),
     r'\textbf{System}' + r' & \textbf{p@1} & \textbf{J/prob.}' * 3 + r' \\', r'\midrule']
for c, lab in FR:
    cells = []
    for b, _ in FB:
        e = Q.get(f'{c}|{b}')
        cells += ['--', '--'] if e is None else [f"{100 * e['pass1']:.1f}" + ('$^{\\dagger}$' if e.get('vs_base', {}).get('p', 1) < 0.05 else ''),
                                                 f"{e['E_per_problem']:.0f}"]
    s.append(lab + ' & ' + ' & '.join(cells) + r' \\')
s += [r'\bottomrule', r'\end{tabular}']
write('qwen_fullfn', '\n'.join(s) + '\n')
