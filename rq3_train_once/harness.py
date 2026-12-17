import json
import time

import numpy as np
import torch

from common import CODEBLEU_LANG, eval_items


def run_eval(name, model, policy, tok, domain, out_path, n=1000, warmup=3):
    from zeus.monitor import ZeusMonitor
    mon = ZeusMonitor(gpu_indices=[0])
    items = eval_items(tok, domain, n)
    for ids, ctx in items[:warmup]:
        model.generate(ids[:ctx], policy)
    model.exit_log = []
    preds, refs, energies, times, layers_all, ntoks = [], [], [], [], [], []
    t0 = time.time()
    for ids, ctx in items:
        mon.begin_window('gen', sync_execution=True)
        out, layers = model.generate(ids[:ctx], policy)
        meas = mon.end_window('gen', sync_execution=True)
        energies.append(meas.gpu_energy[0]); times.append(meas.time)
        preds.append(tok.decode(out, skip_special_tokens=False))
        refs.append(tok.decode(ids[ctx:ctx + 15], skip_special_tokens=False))
        layers_all.append(layers); ntoks.append(len(out))
    wall = time.time() - t0
    res = dict(name=name, domain=domain, n=len(items), preds=preds, refs=refs, energy=energies, time=times,
               exit_layers=layers_all, n_new=ntoks, wall_s=wall)
    res['metrics'] = corpus_metrics(preds, refs, CODEBLEU_LANG[domain])
    res['metrics']['total_energy'] = float(np.sum(energies))
    res['metrics']['total_time'] = float(np.sum(times))
    res['metrics']['throughput'] = float(np.mean([k / t for k, t in zip(ntoks, times)]))
    flat = [l for ls in layers_all for l in ls]
    res['metrics']['mean_layers_run'] = float(np.mean([min(l + 1, 32) for l in flat]))
    json.dump(res, open(out_path, 'w'))
    m = res['metrics']
    print(f"[{domain} | {name}] rougeL={m['rougeL']:.4f} bleu={m['bleu']:.4f} codebleu={m.get('codebleu', float('nan')):.4f} "
          f"E={m['total_energy']:.0f}Ws layers={m['mean_layers_run']:.1f} ({wall:.0f}s)", flush=True)
    return res


def corpus_metrics(preds, refs, lang):
    import evaluate
    from rouge_score import rouge_scorer
    m = {}
    m['rougeL'] = float(evaluate.load('rouge').compute(predictions=preds, references=refs)['rougeL'])
    m['bleu'] = float(evaluate.load('bleu').compute(predictions=preds, references=refs)['bleu'])
    m['chrf'] = float(evaluate.load('chrf').compute(predictions=preds, references=refs)['score'])
    m['exact_match'] = float(np.mean([p == r for p, r in zip(preds, refs)]))
    try:
        from codebleu import calc_codebleu
        cb = calc_codebleu(refs, preds, lang=lang, weights=(0.25, 0.25, 0.25, 0.25), tokenizer=None)
        m['codebleu'] = float(cb['codebleu'])
    except Exception as e:
        m['codebleu'] = float('nan')
    sc = rouge_scorer.RougeScorer(['rougeL'])
    m['rougeL_per_sample'] = [sc.score(r, p)['rougeL'].fmeasure for p, r in zip(preds, refs)]
    return m
