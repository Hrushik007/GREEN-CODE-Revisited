#!/usr/bin/env python3
import os as _gc_os
GC_ROOT = _gc_os.environ.get('GC_ROOT') or _gc_os.path.abspath(_gc_os.path.join(_gc_os.path.dirname(_gc_os.path.abspath(__file__)), '..'))
import json, os, sys, time
import datasets, torch
from transformers import AutoTokenizer

sys.path.insert(0, f'{GC_ROOT}/green_code_upstream')
from src.eval.evaluator import Evaluator
from src.models.opt.modeling_opt_single_head_fixed_exit import OPTEESingleHead

MODEL_ID = f'{GC_ROOT}/models/opt-java'
TOKENIZER_ID = 'facebook/opt-2.7b'
OUTPUT_DIR = f'{GC_ROOT}/rq1_reproduction/results/replication/opt_java'

print("Evaluating the full model (layer 31)...")
tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_ID, use_fast=False)
dataset = datasets.load_dataset('google/code_x_glue_cc_code_completion_token', 'java', trust_remote_code=True)['test']

t0 = time.time()
model = OPTEESingleHead.from_pretrained(MODEL_ID, mode="infer", device_map="cuda")
model.eval()

evaluator = Evaluator(model, tokenizer, dataset, max_ctx_size=1024, device="cuda")
with torch.no_grad():
    codebleu, chrf, rouge, bleu, rest = evaluator.evaluate(
        max_new=15, num_samples=1000, context_fraction=0.2, language="java"
    )
elapsed = time.time() - t0

result = {'exit_index': 31, 'codebleu': codebleu, 'chrf': chrf, 'rouge': rouge, 'bleu': bleu, 'rest': rest, 'eval_time_s': elapsed}
with open(os.path.join(OUTPUT_DIR, f'eval_exit_31.json'), 'w') as f:
    json.dump(result, f, indent=2)
print(f"  CodeBLEU={codebleu['codebleu']:.4f}  Energy={rest['mean_energy']:.1f}mJ  Time={rest['mean_time']:.3f}s")

all_results = []
for exit_idx in [3, 5, 7, 9, 11, 13, 15, 19, 23, 27, 31]:
    with open(os.path.join(OUTPUT_DIR, f'eval_exit_{exit_idx}.json'), 'r') as f:
        all_results.append(json.load(f))

with open(os.path.join(OUTPUT_DIR, 'eval_all_fixed_exits.json'), 'w') as f:
    json.dump(all_results, f, indent=2)

print("\nDone. All results merged.")
