#!/usr/bin/env python3
import os as _gc_os
GC_ROOT = _gc_os.environ.get('GC_ROOT') or _gc_os.path.abspath(_gc_os.path.join(_gc_os.path.dirname(_gc_os.path.abspath(__file__)), '..'))

import gc
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import datasets
import torch
from stable_baselines3 import PPO
from transformers import AutoTokenizer

from src.eval.evaluator import Evaluator
from src.models.opt.modeling_opt_ee_rl import OPTEESingleHeadRLHiddenState


def load_codesearchnet(language):
    print(f"Loading CodeSearchNet ({language})...")

    ds = datasets.load_dataset('code_search_net', language, trust_remote_code=True)

    if 'test' in ds:
        test_ds = ds['test']
    elif 'validation' in ds:
        test_ds = ds['validation']
        print("  WARNING: Using validation split (no test split found)")
    else:
        test_ds = ds['train']
        print("  WARNING: Using train split (no test/validation split found)")

    def convert_to_token_format(example):
        if 'func_code_tokens' in example and example['func_code_tokens']:
            tokens = list(example['func_code_tokens'])
        elif 'whole_func_string' in example and example['whole_func_string']:
            tokens = example['whole_func_string'].split()
        elif 'func_code_string' in example and example['func_code_string']:
            tokens = example['func_code_string'].split()
        else:
            tokens = ['EMPTY']

        example['code'] = ['<s>'] + tokens + ['</s>']
        return example

    test_ds = test_ds.map(convert_to_token_format)
    print(f"  Loaded {len(test_ds)} test samples")

    return test_ds


def load_codesearchnet_train(language):
    print(f"Loading CodeSearchNet train ({language})...")

    ds = datasets.load_dataset('code_search_net', language, trust_remote_code=True)['train']

    def convert_to_string(example):
        if 'whole_func_string' in example and example['whole_func_string']:
            example['code'] = example['whole_func_string']
        elif 'func_code_string' in example and example['func_code_string']:
            example['code'] = example['func_code_string']
        else:
            example['code'] = ''
        return example

    ds = ds.map(convert_to_string)
    print(f"  Loaded {len(ds)} train samples")
    return ds


def parse_eval_result(results):
    if isinstance(results, (list, tuple)) and len(results) == 5:
        codebleu, chrf, rouge, bleu, rest = results
        return {'codebleu': codebleu, 'chrf': chrf, 'rouge': rouge,
                'bleu': bleu, 'rest': rest}
    return results


def print_result(parsed, skip_codebleu=False):
    if not skip_codebleu and parsed.get('codebleu'):
        print(f"  CodeBLEU: {parsed['codebleu']['codebleu']:.4f} | "
              f"Syntax: {parsed['codebleu']['syntax_match_score']:.4f} | "
              f"Dataflow: {parsed['codebleu']['dataflow_match_score']:.4f}")
    print(f"  BLEU: {parsed['bleu']['bleu']:.4f} | "
          f"RougeL: {parsed['rouge']['rougeL']:.4f}")
    print(f"  Total Energy: {parsed['rest']['total_energy']:.1f} Ws | "
          f"Total Time: {parsed['rest']['total_time']:.1f}s | "
          f"Throughput: {parsed['rest']['mean_through']:.1f} tok/s")


def main():
    print("=" * 60)
    print("Zero-shot evaluation on CodeSearchNet")
    print("Java-trained RL agent → new programming language")
    print("=" * 60)

    if len(sys.argv) < 3:
        print("Usage: python3 codesearchnet_eval.py <rl_model_path> <language>")
        print("  language: javascript | js | go")
        print("\nExample:")
        print("  python3 codesearchnet_eval.py \\")
        print(f"    {GC_ROOT}/rq1_reproduction/results/rl_checkpoints/.../final_model \\")
        print("    javascript")
        sys.exit(1)

    rl_model_path = sys.argv[1]
    language = sys.argv[2].lower()

    lang_map = {'javascript': 'javascript', 'js': 'javascript', 'go': 'go', 'golang': 'go'}
    if language not in lang_map:
        print(f"ERROR: Unsupported language '{language}'")
        print(f"Supported: {list(lang_map.keys())}")
        sys.exit(1)
    language = lang_map[language]

    print(f"RL model: {rl_model_path}")
    print(f"Target language: {language}")

    model_id = f'{GC_ROOT}/models/opt-java'
    origin_model_id = 'facebook/opt-2.7b'
    num_samples = 1000
    max_new = 15
    context_fraction = 0.2

    thresholds = [0.6, 0.8, 0.9, 0.91, 0.92]
    exit_indices = [3, 5, 7, 9, 11, 13, 15, 19, 23, 27]

    path_to_results = f"{GC_ROOT}/rq1_reproduction/results/transfer/{language}"
    os.makedirs(path_to_results, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    dataset = load_codesearchnet(language)

    print("Loading tokenizers...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=False)
    base_tokenizer = AutoTokenizer.from_pretrained(origin_model_id, use_fast=False)

    skip_codebleu = False
    try:
        from codebleu import calc_codebleu
        calc_codebleu(["int x = 1;"], ["int x = 1;"], lang=language,
                      weights=(0.25, 0.25, 0.25, 0.25))
        print(f"CodeBLEU: supported for {language} ✓")
    except Exception as e:
        print(f"CodeBLEU: NOT supported for {language} ({e})")
        print("  Will use skip_codebleu=True (BLEU/RougeL only)")
        skip_codebleu = True

    all_results = []
    total_configs = 2 + len(thresholds)

    config_num = 1
    print(f"\n{'='*60}")
    print(f"  [{config_num}/{total_configs}] Full Model (OPT-Java) on {language}")
    print(f"{'='*60}")

    model_full = OPTEESingleHeadRLHiddenState.from_pretrained(
        model_id, mode="infer", device_map=device
    )
    evaluator = Evaluator(model_full, tokenizer, dataset)

    t0 = time.time()
    results_full = evaluator.evaluate(
        num_samples=num_samples, max_new=max_new,
        context_fraction=context_fraction, language=language,
        skip_codebleu=skip_codebleu
    )
    eval_time = time.time() - t0

    out_file = f'{path_to_results}/eval_full_model_{language}.json'
    with open(out_file, 'w') as f:
        json.dump(results_full, f, indent=2)
    print(f"  Saved: {out_file} ({eval_time:.0f}s)")

    parsed = parse_eval_result(results_full)
    parsed['config'] = 'Full Model'
    parsed['eval_time_s'] = eval_time
    all_results.append(parsed)
    print_result(parsed, skip_codebleu)

    model_full.cpu()
    del model_full, evaluator
    gc.collect()
    torch.cuda.empty_cache()

    config_num = 2
    print(f"\n{'='*60}")
    print(f"  [{config_num}/{total_configs}] Base Model (facebook/opt-2.7b) on {language}")
    print(f"{'='*60}")

    try:
        base_model = OPTEESingleHeadRLHiddenState.from_pretrained(
            origin_model_id, mode="infer", device_map=device
        )
        evaluator = Evaluator(base_model, base_tokenizer, dataset)

        t0 = time.time()
        results_base = evaluator.evaluate(
            num_samples=num_samples, max_new=max_new,
            context_fraction=context_fraction, language=language,
            skip_codebleu=skip_codebleu
        )
        eval_time = time.time() - t0

        out_file = f'{path_to_results}/eval_base_model_{language}.json'
        with open(out_file, 'w') as f:
            json.dump(results_base, f, indent=2)
        print(f"  Saved: {out_file} ({eval_time:.0f}s)")

        parsed = parse_eval_result(results_base)
        parsed['config'] = 'Base Model'
        parsed['eval_time_s'] = eval_time
        all_results.insert(0, parsed)
        print_result(parsed, skip_codebleu)

        base_model.cpu()
        del base_model, evaluator
        gc.collect()
        torch.cuda.empty_cache()

    except Exception as e:
        print(f"  WARNING: Base model evaluation failed: {e}")
        print(f"  Continuing without base model...")

    for i, thr in enumerate(thresholds):
        config_num = i + 3
        print(f"\n{'='*60}")
        print(f"  [{config_num}/{total_configs}] GC(T={thr}) — ZERO-SHOT TRANSFER to {language}")
        print(f"{'='*60}")

        model = OPTEESingleHeadRLHiddenState.from_pretrained(
            model_id,
            exit_indices=exit_indices,
            threshold=thr,
            device_map=device,
            mode="infer_ee",
            measure_rl_energy=False
        )

        rl_model = PPO.load(rl_model_path, device=device)
        model.model.decoder.set_RL_model(rl_model)

        evaluator = Evaluator(model, tokenizer, dataset)

        t0 = time.time()
        results = evaluator.evaluate(
            num_samples=num_samples, max_new=max_new,
            context_fraction=context_fraction, language=language,
            skip_codebleu=skip_codebleu
        )
        eval_time = time.time() - t0

        layers = model.get_exit_layers()

        out_file = f'{path_to_results}/eval_gc_thresh_{thr}_{language}.json'
        with open(out_file, 'w') as f:
            json.dump(results, f, indent=2)

        layers_file = f'{path_to_results}/eval_gc_thresh_{thr}_{language}_exit_layers.json'
        with open(layers_file, 'w') as f:
            json.dump(layers, f, indent=2)

        print(f"  Saved: {out_file} ({eval_time:.0f}s)")

        parsed = parse_eval_result(results)
        parsed['config'] = f'GC(T={thr})'
        parsed['eval_time_s'] = eval_time
        parsed['exit_layers'] = layers
        all_results.append(parsed)
        print_result(parsed, skip_codebleu)

        model.cpu()
        del model, rl_model, evaluator
        gc.collect()
        torch.cuda.empty_cache()

    combined_file = f'{path_to_results}/eval_transfer_zeroshot_{language}.json'
    with open(combined_file, 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"\n{'='*110}")
    print(f"SUMMARY — Zero-Shot Transfer: Java RL Agent → {language.upper()}")
    print(f"OPT-2.7B, {num_samples} samples, ctx={context_fraction}, max_new={max_new}")
    print(f"{'='*110}")

    header = f"{'Config':<14} {'RougeL':>8} {'BLEU':>8}"
    if not skip_codebleu:
        header += f" {'CodeBLEU':>10} {'Syntax':>8} {'Dataflow':>10}"
    header += f" {'TotalE(Ws)':>12} {'TotalT(s)':>10} {'Thru(t/s)':>10}"
    print(header)
    print(f"{'-'*110}")

    for c in all_results:
        row = f"{c['config']:<14} {c['rouge']['rougeL']:>8.4f} {c['bleu']['bleu']:>8.4f}"
        if not skip_codebleu and c.get('codebleu'):
            row += (f" {c['codebleu']['codebleu']:>10.4f}"
                    f" {c['codebleu']['syntax_match_score']:>8.4f}"
                    f" {c['codebleu']['dataflow_match_score']:>10.4f}")
        row += (f" {c['rest']['total_energy']:>12.1f}"
                f" {c['rest']['total_time']:>10.1f}"
                f" {c['rest']['mean_through']:>10.1f}")
        print(row)

    full = next((c for c in all_results if c['config'] == 'Full Model'), None)
    if full:
        full_e = full['rest']['total_energy']
        full_t = full['rest']['total_time']
        print(f"\n{'Energy & Time Savings vs Full Model:'}")
        for c in all_results:
            if c['config'].startswith('GC'):
                e_save = (1 - c['rest']['total_energy'] / full_e) * 100
                t_save = (1 - c['rest']['total_time'] / full_t) * 100
                print(f"  {c['config']}: Energy {e_save:+.1f}% | Time {t_save:+.1f}%")

    print(f"{'='*110}")
    print(f"\nResults saved: {combined_file}")
    print(f"Done.")


if __name__ == "__main__":
    main()
