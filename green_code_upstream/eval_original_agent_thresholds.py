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


def parse_eval_result(results):
    if isinstance(results, (list, tuple)) and len(results) == 5:
        codebleu, chrf, rouge, bleu, rest = results
        return {'codebleu': codebleu, 'chrf': chrf, 'rouge': rouge,
                'bleu': bleu, 'rest': rest}
    return results


def main():
    print("=" * 60)
    print("GREEN-CODE agent: threshold sweep (OPT-2.7B x JavaCorpus)")
    print("Matches paper methodology: 1000 samples, ctx=0.2, max_new=15")
    print("=" * 60)

    if len(sys.argv) < 2:
        print("Usage: python3 eval_original_agent_thresholds.py <path_to_rl_model>")
        print("Example: python3 eval_original_agent_thresholds.py "
              f"{GC_ROOT}/rq1_reproduction/results/rl_checkpoints/opt_java__1787036086__opt_java_ppo/final_model")
        sys.exit(1)

    rl_model_path = sys.argv[1]
    print(f"RL model path: {rl_model_path}")

    model_id = f'{GC_ROOT}/models/opt-java'
    origin_model_id = 'facebook/opt-2.7b'
    language = 'java'
    num_samples = 1000
    max_new = 15
    context_fraction = 0.2

    thresholds = [0.6, 0.8, 0.9, 0.91, 0.92]
    exit_indices = [3, 5, 7, 9, 11, 13, 15, 19, 23, 27]

    path_to_results = f"{GC_ROOT}/rq1_reproduction/results/replication/opt_java"
    os.makedirs(path_to_results, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    print("\nLoading dataset (JavaCorpus test split)...")
    dataset = datasets.load_dataset(
        'google/code_x_glue_cc_code_completion_token', language,
        trust_remote_code=True
    )['test']
    print(f"Test set size: {len(dataset)} | Evaluating: {num_samples} samples")

    print("Loading tokenizers...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=False)
    base_tokenizer = AutoTokenizer.from_pretrained(origin_model_id, use_fast=False)

    all_results = []

    print(f"\n{'='*60}")
    print(f"  [1/7] Full Model (fine-tuned opt-java, mode='infer')")
    print(f"{'='*60}")

    model_full = OPTEESingleHeadRLHiddenState.from_pretrained(
        model_id, mode="infer", device_map=device
    )
    evaluator = Evaluator(model_full, tokenizer, dataset)

    t0 = time.time()
    results_full = evaluator.evaluate(
        num_samples=num_samples, max_new=max_new,
        context_fraction=context_fraction, language=language
    )
    eval_time = time.time() - t0

    out_file = f'{path_to_results}/eval_full_model_{context_fraction}ctx_{num_samples}samples_{max_new}maxnew_{language}.json'
    with open(out_file, 'w') as f:
        json.dump(results_full, f, indent=2)
    print(f"  Saved: {out_file}")

    parsed = parse_eval_result(results_full)
    parsed['config'] = 'Full Model'
    parsed['eval_time_s'] = eval_time
    all_results.append(parsed)

    print(f"  CodeBLEU: {parsed['codebleu']['codebleu']:.4f} | "
          f"BLEU: {parsed['bleu']['bleu']:.4f} | "
          f"RougeL: {parsed['rouge']['rougeL']:.4f}")
    print(f"  Total Energy: {parsed['rest']['total_energy']:.1f} Ws | "
          f"Total Time: {parsed['rest']['total_time']:.1f}s | "
          f"Throughput: {parsed['rest']['mean_through']:.1f} tok/s")
    print(f"  Eval duration: {eval_time:.0f}s")

    model_full.cpu()
    del model_full, evaluator
    gc.collect()
    torch.cuda.empty_cache()

    print(f"\n{'='*60}")
    print(f"  [2/7] Base Model (facebook/opt-2.7b, mode='infer')")
    print(f"{'='*60}")

    try:
        base_model = OPTEESingleHeadRLHiddenState.from_pretrained(
            origin_model_id, mode="infer", device_map=device
        )
        evaluator = Evaluator(base_model, base_tokenizer, dataset)

        t0 = time.time()
        results_base = evaluator.evaluate(
            num_samples=num_samples, max_new=max_new,
            context_fraction=context_fraction, language=language
        )
        eval_time = time.time() - t0

        out_file = f'{path_to_results}/eval_base_model_{context_fraction}ctx_{num_samples}samples_{max_new}maxnew_{language}.json'
        with open(out_file, 'w') as f:
            json.dump(results_base, f, indent=2)
        print(f"  Saved: {out_file}")

        parsed = parse_eval_result(results_base)
        parsed['config'] = 'Base Model'
        parsed['eval_time_s'] = eval_time
        all_results.insert(0, parsed)

        print(f"  CodeBLEU: {parsed['codebleu']['codebleu']:.4f} | "
              f"BLEU: {parsed['bleu']['bleu']:.4f} | "
              f"RougeL: {parsed['rouge']['rougeL']:.4f}")
        print(f"  Total Energy: {parsed['rest']['total_energy']:.1f} Ws | "
              f"Total Time: {parsed['rest']['total_time']:.1f}s | "
              f"Throughput: {parsed['rest']['mean_through']:.1f} tok/s")
        print(f"  Eval duration: {eval_time:.0f}s")

        base_model.cpu()
        del base_model, evaluator
        gc.collect()
        torch.cuda.empty_cache()

    except Exception as e:
        print(f"  WARNING: Base model evaluation failed: {e}")
        print(f"  This may happen if facebook/opt-2.7b needs to be downloaded.")
        print(f"  Continuing without base model...")

    for i, thr in enumerate(thresholds):
        config_num = i + 3
        print(f"\n{'='*60}")
        print(f"  [{config_num}/7] GC(T={thr})")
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
            context_fraction=context_fraction, language=language
        )
        eval_time = time.time() - t0

        layers = model.get_exit_layers()

        out_file = (f'{path_to_results}/eval_rl_model_opt27b_thresh_{thr}_{context_fraction}ctx_'
                    f'{num_samples}samples_{max_new}maxnew_{language}.json')
        with open(out_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"  Saved: {out_file}")

        layers_file = (f'{path_to_results}/eval_rl_model_opt27b_thresh_{thr}_{context_fraction}ctx_'
                       f'{num_samples}samples_{max_new}maxnew_{language}_exit_layers.json')
        with open(layers_file, 'w') as f:
            json.dump(layers, f, indent=2)

        parsed = parse_eval_result(results)
        parsed['config'] = f'GC(T={thr})'
        parsed['eval_time_s'] = eval_time
        parsed['exit_layers'] = layers
        all_results.append(parsed)

        print(f"  CodeBLEU: {parsed['codebleu']['codebleu']:.4f} | "
              f"BLEU: {parsed['bleu']['bleu']:.4f} | "
              f"RougeL: {parsed['rouge']['rougeL']:.4f}")
        print(f"  Total Energy: {parsed['rest']['total_energy']:.1f} Ws | "
              f"Total Time: {parsed['rest']['total_time']:.1f}s | "
              f"Throughput: {parsed['rest']['mean_through']:.1f} tok/s")
        print(f"  Eval duration: {eval_time:.0f}s")

        model.cpu()
        del model, rl_model, evaluator
        gc.collect()
        torch.cuda.empty_cache()

    combined_file = f'{path_to_results}/eval_unified_all_configs.json'
    with open(combined_file, 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"\n{'='*110}")
    print(f"SUMMARY — OPT-2.7B x JavaCorpus (1000 samples, ctx=0.2, max_new=15)")
    print(f"{'='*110}")
    print(f"{'Config':<14} {'RougeL':>8} {'BLEU':>8} {'CodeBLEU':>10} {'Syntax':>8} {'Dataflow':>10} "
          f"{'TotalE(Ws)':>12} {'TotalT(s)':>10} {'Thru(t/s)':>10}")
    print(f"{'-'*110}")
    for c in all_results:
        print(f"{c['config']:<14} {c['rouge']['rougeL']:>8.4f} {c['bleu']['bleu']:>8.4f} "
              f"{c['codebleu']['codebleu']:>10.4f} {c['codebleu']['syntax_match_score']:>8.4f} "
              f"{c['codebleu']['dataflow_match_score']:>10.4f} {c['rest']['total_energy']:>12.1f} "
              f"{c['rest']['total_time']:>10.1f} {c['rest']['mean_through']:>10.1f}")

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
    print(f"\nCombined results: {combined_file}")
    print(f"Next: python3 plot_original_agent_thresholds.py")


if __name__ == "__main__":
    main()
