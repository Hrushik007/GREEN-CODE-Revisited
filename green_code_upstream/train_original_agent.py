#!/usr/bin/env python3

import os as _gc_os
GC_ROOT = _gc_os.environ.get('GC_ROOT') or _gc_os.path.abspath(_gc_os.path.join(_gc_os.path.dirname(_gc_os.path.abspath(__file__)), '..'))
import os
import sys
import time
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import datasets
import torch
from transformers import AutoTokenizer
from gymnasium.utils.env_checker import check_env
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList
from stable_baselines3.common.logger import configure

from src.models.rl.enviornments.env_rand import (
    HiddenStateGenerateRandom, SaveModelCallback, RewardCallback, linear_schedule
)


def main():
    print("=" * 60)
    print("GREEN-CODE agent training (OPT-2.7B on JavaCorpus)")
    print("=" * 60)

    MODEL_ID = f'{GC_ROOT}/models/opt-java'
    TOKENIZER_BASE = 'facebook/opt-2.7b'
    DATASET_NAME = 'google/code_x_glue_cc_code_completion_token'
    LANGUAGE = 'java'

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    tokenizer_config_path = os.path.join(MODEL_ID, 'tokenizer_config.json')
    if not os.path.exists(tokenizer_config_path):
        print(f"Tokenizer files not found in {MODEL_ID}. Downloading from {TOKENIZER_BASE}...")
        tok = AutoTokenizer.from_pretrained(TOKENIZER_BASE, use_fast=False)
        tok.save_pretrained(MODEL_ID)
        print("Tokenizer files saved to model directory.")
    else:
        print("Tokenizer files found in model directory.")

    print(f"Loading dataset: {DATASET_NAME} ({LANGUAGE})...")
    dataset = datasets.load_dataset(DATASET_NAME, LANGUAGE, trust_remote_code=True)['train']
    print(f"Train set size: {len(dataset)} samples")

    def dataset_array_to_string(example):
        example["code"] = ' '.join(example["code"][1:-1])
        return example

    print("Preprocessing dataset (array -> string)...")
    dataset = dataset.map(dataset_array_to_string)

    print("Initializing RL environment (this loads the OPT model onto GPU)...")
    env = HiddenStateGenerateRandom(
        model_id=MODEL_ID,
        num_layers=32,
        device=device,
        dataset=dataset,
        debug=False,
        allowed_exits=[3, 5, 7, 9, 11, 13, 15, 19, 23, 27],
        model_max_ctx=1024,
        start_sample=0,
        max_samples=None,
        max_new=15
    )
    print("Environment created. Running check_env...")
    check_env(env)
    print("Environment check passed.")

    time_curr = int(time.time())
    model_name = "opt_java_ppo"

    save_path = f"{GC_ROOT}/rq1_reproduction/results/rl_checkpoints/opt_java__{time_curr}__{model_name}"
    reward_path = f"{GC_ROOT}/rq1_reproduction/results/rl_rewards__{time_curr}.json"
    log_dir = f"{GC_ROOT}/rq1_reproduction/logs/opt_java__{time_curr}"

    os.makedirs(save_path, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    print(f"Checkpoints: {save_path}")
    print(f"Rewards log: {reward_path}")
    print(f"TB logs:     {log_dir}")

    save_model_callback = SaveModelCallback(save_freq=10000, save_path=save_path)
    reward_callback = RewardCallback(file_path=reward_path)

    new_logger = configure(log_dir, ["stdout", "csv", "tensorboard"])

    policy_kwargs = dict(net_arch=dict(pi=[64, 64], vf=[64, 64]))

    print("Initializing PPO agent...")
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        learning_rate=linear_schedule(5e-5),
        tensorboard_log=log_dir,
        policy_kwargs=policy_kwargs,
        seed=420,
        n_steps=4096,
        batch_size=512,
        n_epochs=6,
        device="cuda"
    )
    model.set_logger(new_logger)

    callback = CallbackList([save_model_callback, reward_callback])

    print("=" * 60)
    print("Starting RL training: 500,000 timesteps")
    print("Estimated time: 6-12 hours")
    print("=" * 60)
    model.learn(total_timesteps=500_000, callback=callback, progress_bar=True)
    print("Training finished!")

    final_path = os.path.join(save_path, "final_model")
    model.save(final_path)
    print(f"Final model saved to: {final_path}")
    print(f"To evaluate, run:")
    print(f"  python3 eval_original_agent.py {final_path}")


if __name__ == "__main__":
    main()
