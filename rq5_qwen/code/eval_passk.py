#!/usr/bin/env python3
import os as _gc_os
GC_ROOT = _gc_os.environ.get('GC_ROOT') or _gc_os.path.abspath(_gc_os.path.join(_gc_os.path.dirname(_gc_os.path.abspath(__file__)), '../..'))
import argparse, json, os, resource, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
import datasets
import numpy as np
import torch
from qcommon import QDIR, FeatureController, SubsetLowRankHead, load_q, load_qadapters, tokenizer
from kvqwen import KVExitQwen

RUN = 'qanc_a5'
PY = __import__('sys').executable
TOOLS = f'{GC_ROOT}/tools'
NODE = f'{TOOLS}/node/node-v20.18.1-linux-x64/bin/node'
JAVA = f'{TOOLS}/jdk/jdk-21.0.13.1+2/bin/java'
OUT = f'{QDIR}/out/passk'; os.makedirs(OUT, exist_ok=True)
HE_STOP = ['\ndef ', '\nclass ', '\nif __name__', '\nprint(', '\n#']


def humaneval():
    ds = datasets.load_dataset('openai_humaneval', split='test')
    return [dict(id=e['task_id'], prompt=e['prompt'], stop=HE_STOP, max_new=512,
                 program=lambda c, e=e: e['prompt'] + c + '\n\n' + e['test'] + f"\ncheck({e['entry_point']})\n") for e in ds]


def mbpp():
    full = datasets.load_dataset('google-research-datasets/mbpp', 'full')
    shots = [e for e in full['prompt'] if e['task_id'] in (2, 3, 4)]
    fmt = lambda e: (f"You are an expert Python programmer, and here is your task: {e['text']} Your code should pass these tests:\n\n"
                     + '\n'.join(e['test_list']) + '\n[BEGIN]\n')
    head = ''.join(fmt(e) + e['code'].replace('\r\n', '\n') + '\n[DONE]\n\n' for e in shots)
    return [dict(id=e['task_id'], prompt=head + fmt(e), stop=['[DONE]'], max_new=384,
                 program=lambda c, e=e: (e['test_setup_code'] or '') + '\n' + c + '\n\n' + '\n'.join(e['test_list']) + '\n')
            for e in full['test']]


def multipl_e(lang):
    ds = datasets.load_dataset('nuprl/MultiPL-E', f'humaneval-{lang}', split='test')
    return [dict(id=e['name'], prompt=e['prompt'], stop=e['stop_tokens'], max_new=512, lang=lang,
                 program=lambda c, e=e: e['prompt'] + c + '\n' + e['tests']) for e in ds]


def truncate(text, stops):
    cut = min([text.find(s) for s in stops if s in text] + [len(text)])
    return text[:cut]


def _limits():
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30)); resource.setrlimit(resource.RLIMIT_CPU, (15, 15))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def _limits_jvm():
    resource.setrlimit(resource.RLIMIT_CPU, (60, 60))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def run_program(src, lang='py'):
    with tempfile.TemporaryDirectory() as d:
        name, cmd, lim, to = {'py': ('prog.py', [PY, '-I'], _limits, 15), 'js': ('prog.js', [NODE], _limits, 15),
                              'java': ('Problem.java', [JAVA, '-ea', '-Xmx1g', '-XX:+UseSerialGC', '-cp', f'{TOOLS}/javatuples/javatuples-1.2.jar'], _limits_jvm, 30)}[lang]
        f = os.path.join(d, name); open(f, 'w').write(src)
        try:
            r = subprocess.run(['unshare', '-rn'] + cmd + [f], cwd=d, capture_output=True, timeout=to, preexec_fn=lim,
                               env={'PATH': '/usr/bin:/bin', 'HOME': d})
            return r.returncode == 0
        except subprocess.TimeoutExpired:
            return False


def build(cfg):
    bb, pol = cfg.split('_', 1)
    if bb == 'qsmall':
        return KVExitQwen(load_q('small')), 'full'
    if bb == 'qbase':
        return KVExitQwen(load_q('base')), 'full'
    m = load_q(f'anchored:{RUN}')
    if pol == 'full':
        return KVExitQwen(m), 'full'
    if pol.startswith('fix'):
        return KVExitQwen(m, adapters=load_qadapters(RUN)), ('fixed', int(pol[3:]))
    t, s = (pol[4:].split('s') + ['0'])[:2]
    ck = torch.load(f'{QDIR}/ckpt/controller_{RUN}_s{s}.pt', map_location='cuda')
    c = FeatureController().cuda(); c.load_state_dict(ck['state']); c.eval()
    dec = KVExitQwen(m, adapters=load_qadapters(RUN), lowrank=SubsetLowRankHead(f'{QDIR}/ckpt/lowrank_{RUN}.pt'))
    dec.enable_graphs(c)
    return dec, ('feature', c, {float(k): v for k, v in ck['theta'].items()}[int(t) / 100])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--configs', nargs='+', required=True)
    ap.add_argument('--benches', nargs='+', default=['humaneval', 'mbpp'])
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--tag', default='')
    args = ap.parse_args()
    from zeus.monitor import ZeusMonitor
    tok = tokenizer(); mon = ZeusMonitor(gpu_indices=[0])
    for cfg in args.configs:
        todo = [b for b in args.benches if not os.path.exists(f'{OUT}/{cfg}{args.tag}__{b}.json')]
        if not todo:
            continue
        dec, pol = build(cfg)
        for b in todo:
            probs = {'humaneval': humaneval, 'mbpp': mbpp, 'humaneval_js': lambda: multipl_e('js'),
                     'humaneval_java': lambda: multipl_e('java')}[b]()[:args.limit]
            for p in probs[:2]:
                dec.generate(tok(p['prompt'])['input_ids'], pol, max_new=16)
            dec.exit_log = []
            recs = []
            t0 = time.time()
            for p in probs:
                ids = tok(p['prompt'])['input_ids']
                stop = lambda out, st=p['stop']: any(s in tok.decode(out[-24:]) for s in st)
                mon.begin_window('g', sync_execution=True)
                out, layers = dec.generate(ids, pol, max_new=p['max_new'], stop=stop)
                meas = mon.end_window('g', sync_execution=True)
                comp = truncate(tok.decode(out, skip_special_tokens=True), p['stop'])
                recs.append(dict(id=p['id'], completion=comp, n_new=len(out), layers=layers, energy=meas.gpu_energy[0],
                                 time=meas.time))
            wall = time.time() - t0
            with ThreadPoolExecutor(16) as ex:
                passed = list(ex.map(lambda pr: run_program(pr[0]['program'](pr[1]['completion']), pr[0].get('lang', 'py')),
                                     zip(probs, recs)))
            for r, ok in zip(recs, passed):
                r['passed'] = bool(ok)
            nl = dec.NL
            flat = [min(l + 1, nl) for r in recs for l in r['layers']]
            res = dict(cfg=cfg, bench=b, n=len(recs), pass1=float(np.mean(passed)), energy_J=float(np.sum([r['energy'] for r in recs])),
                       time_s=float(np.sum([r['time'] for r in recs])), tokens=int(sum(r['n_new'] for r in recs)),
                       mean_layers=float(np.mean(flat)), n_layers=nl, wall_s=wall, records=recs)
            res['J_per_token'] = res['energy_J'] / res['tokens']; res['ms_per_token'] = 1000 * res['time_s'] / res['tokens']
            json.dump(res, open(f'{OUT}/{cfg}{args.tag}__{b}.json', 'w'))
            print(f"[{b} | {cfg}] pass@1={res['pass1']:.3f} E={res['energy_J']:.0f}J ({res['J_per_token']:.3f} J/tok) "
                  f"layers={res['mean_layers']:.1f}/{nl} tokens={res['tokens']} ({wall:.0f}s)", flush=True)
        dec = None; torch.cuda.empty_cache()
    print('PASSK_DONE', flush=True)


if __name__ == '__main__':
    main()
