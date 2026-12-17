#!/usr/bin/env python3
import os as _gc_os
GC_ROOT = _gc_os.environ.get('GC_ROOT') or _gc_os.path.abspath(_gc_os.path.join(_gc_os.path.dirname(_gc_os.path.abspath(__file__)), '..'))

import gc
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import datasets
import torch
from stable_baselines3 import PPO
from transformers import AutoTokenizer

from src.eval.evaluator import Evaluator
from src.models.opt.modeling_opt_ee_rl import OPTEESingleHeadRLHiddenState


def main():
    print("=" * 60)
    print("GREEN-CODE agent evaluation (OPT-2.7B on JavaCorpus)")
    print("=" * 60)

    if len(sys.argv) < 2:
        print("Usage: python3 eval_original_agent.py <path_to_trained_rl_model>")
        print(f"Example: python3 eval_original_agent.py {GC_ROOT}/rq1_reproduction/results/rl_checkpoints/.../final_model")
        sys.exit(1)

    rl_model_path = sys.argv[1]
    print(f"RL model path: {rl_model_path}")

    model_id = f'{GC_ROOT}/models/opt-java'
    origin_model_id = 'facebook/opt-2.7b'
    language = 'java'
    num_samples = 10000
    max_new = 15
    context_fraction = 0.2

    thresholds = [0.6, 0.8, 0.9, 0.91, 0.92]
    exit_indices = [3, 5, 7, 9, 11, 13, 15, 19, 23, 27]

    path_to_results = f"{GC_ROOT}/rq1_reproduction/results/replication/opt_java"
    os.makedirs(path_to_results, exist_ok=True)

    print("Loading dataset...")
    dataset = datasets.load_dataset(
        'google/code_x_glue_cc_code_completion_token', language, trust_remote_code=True
    )['test']
    print(f"Test set size: {len(dataset)} samples")

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(origin_model_id, use_fast=False)

    for thr in thresholds:
        print(f"\n{'=' * 50}")
        print(f"  Threshold: {thr}")
        print(f"{'=' * 50}")

        print("Loading OPT model with early exit...")
        model = OPTEESingleHeadRLHiddenState.from_pretrained(
            model_id,
            exit_indices=exit_indices,
            threshold=thr,
            device_map="cuda",
            mode="infer_ee",
            measure_rl_energy=False
        )

        print(f"Loading RL agent from {rl_model_path}...")
        rl_model = PPO.load(rl_model_path, device="cuda")
        model.model.decoder.set_RL_model(rl_model)

        evaluator = Evaluator(model, tokenizer, dataset)

        print("Running evaluation...")
        results = evaluator.evaluate(
            num_samples=num_samples,
            max_new=max_new,
            context_fraction=context_fraction,
            language=language
        )

        layers = model.get_exit_layers()

        results_file = (
            f'{path_to_results}/eval_rl_model_opt27b_thresh_{thr}_{context_fraction}ctx_'
            f'{num_samples}_samples_{max_new}_maxnew_{language}.json'
        )
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"Results saved to: {results_file}")

        layers_file = (
            f'{path_to_results}/eval_rl_model_opt27b_thresh_{thr}_{context_fraction}ctx_'
            f'{num_samples}_samples_{max_new}_maxnew_{language}_exit_layers.json'
        )
        with open(layers_file, 'w') as f:
            json.dump(layers, f, indent=2)
        print(f"Exit layers saved to: {layers_file}")

        if isinstance(results, tuple) and len(results) == 5:
            codebleu, chrf, rouge, bleu, rest = results
            print(f"  CodeBLEU:  {codebleu['codebleu']:.4f}")
            print(f"  BLEU:      {bleu['bleu']:.4f}")
            print(f"  RougeL:    {rouge['rougeL']:.4f}")
            print(f"  ChrF:      {chrf['score']:.2f}")
            print(f"  Energy:    {rest['mean_energy']:.4f} J (mean)")
            print(f"  Time:      {rest['mean_time']:.4f} s (mean)")

        model.cpu()
        del model, rl_model, evaluator
        gc.collect()
        torch.cuda.empty_cache()

    print("\n" + "=" * 60)
    print("All threshold evaluations complete!")
    print(f"Results saved to: {path_to_results}")
    print("Next step: python3 plot_original_agent_thresholds.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
