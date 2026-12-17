#!/usr/bin/env python3
import os as _gc_os
GC_ROOT = _gc_os.environ.get('GC_ROOT') or _gc_os.path.abspath(_gc_os.path.join(_gc_os.path.dirname(_gc_os.path.abspath(__file__)), '..'))
import gc, json, os, sys, time
sys.path.insert(0, f'{GC_ROOT}/green_code_upstream')
import torch
from stable_baselines3 import PPO
from transformers import AutoTokenizer
from src.eval.evaluator import Evaluator
from src.models.opt.modeling_opt_ee_rl import OPTEESingleHeadRLHiddenState
from codesearchnet_eval import load_codesearchnet, parse_eval_result

MODEL = f'{GC_ROOT}/models/opt-java'
BASE = 'facebook/opt-2.7b'
CKPT = f'{GC_ROOT}/rq1_reproduction/results/rl_checkpoints/opt_java__1787036086__opt_java_ppo/final_model'
EXITS = [3, 5, 7, 9, 11, 13, 15, 19, 23, 27]
OUT = f'{GC_ROOT}/rq1_rq2_diagnostics/out/gen_java_csn'
N = int(os.environ.get('N', 1000))
os.makedirs(OUT, exist_ok=True)

ds = load_codesearchnet('java')
results = []


def run(name, model, tok, layers_fn=None):
    ev = Evaluator(model, tok, ds)
    t0 = time.time()
    r = ev.evaluate(num_samples=N, max_new=15, context_fraction=0.2, language='java', skip_codebleu=True)
    p = parse_eval_result(r); p['config'] = name; p['eval_time_s'] = time.time() - t0
    if layers_fn:
        p['exit_layers'] = layers_fn()
    json.dump(p, open(f'{OUT}/{name}.json', 'w'), indent=1, default=float)
    print(f"{name}: rougeL={p['rouge']['rougeL']:.4f} bleu={p['bleu']['bleu']:.4f} "
          f"E={p['rest']['total_energy']:.0f}Ws", flush=True)
    results.append(p)


tok = AutoTokenizer.from_pretrained(MODEL, use_fast=False)
m = OPTEESingleHeadRLHiddenState.from_pretrained(MODEL, mode='infer', device_map='cuda')
run('full_model', m, tok); m.cpu(); del m; gc.collect(); torch.cuda.empty_cache()

btok = AutoTokenizer.from_pretrained(BASE, use_fast=False)
m = OPTEESingleHeadRLHiddenState.from_pretrained(BASE, mode='infer', device_map='cuda')
run('base_model', m, btok); m.cpu(); del m; gc.collect(); torch.cuda.empty_cache()

for T in [0.6, 0.9]:
    m = OPTEESingleHeadRLHiddenState.from_pretrained(MODEL, exit_indices=EXITS, threshold=T, device_map='cuda',
                                                     mode='infer_ee', measure_rl_energy=False)
    m.model.decoder.set_RL_model(PPO.load(CKPT, device='cuda'))
    run(f'gc_T{T}', m, tok, layers_fn=m.get_exit_layers)
    m.cpu(); del m; gc.collect(); torch.cuda.empty_cache()

json.dump(results, open(f'{OUT}/all.json', 'w'), indent=1, default=float)
print('GEN_DONE')
