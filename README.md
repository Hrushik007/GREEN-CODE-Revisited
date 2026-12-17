# GREEN-CODE Revisited: Replication and Negative Results for Energy-Aware Early Exit in Code Completion

This is the replication package of the ICPC 2027 RENE paper of the same title.
The paper reproduces GREEN-CODE [Ilager, Briem, Brandic, CCGrid 2025], a reinforcement-learning agent that stops a
code model's forward pass early to save energy. It does this for OPT-2.7B on Java (**RQ1**), replicates it on six
further language sets (**RQ2**), tests a design trained once on Java (**RQ3**), and measures it under KV-cached
decoding (**RQ4**) and with executed tests (**RQ5**). Each research question has its own folder, and each folder has
a `run.sh` that runs its experiments in order.

| What | Where |
|---|---|
| Code and summary results | this repository |
| Per-sample outputs and energy logs, traces, agents, adapters and decision heads (2.1 GB) | Hugging Face dataset [`Hrushik-Hegde/GREEN-CODE-Revisited-data`](https://huggingface.co/datasets/Hrushik-Hegde/GREEN-CODE-Revisited-data), DOI [10.57967/hf/12533](https://doi.org/10.57967/hf/12533) |
| Merged model weights (13.7 GB) | Hugging Face models [`Hrushik-Hegde/opt-2.7b-train-once-anchored-fp32`](https://huggingface.co/Hrushik-Hegde/opt-2.7b-train-once-anchored-fp32), [`Hrushik-Hegde/qwen2.5-coder-1.5b-train-once-anchored-bf16`](https://huggingface.co/Hrushik-Hegde/qwen2.5-coder-1.5b-train-once-anchored-bf16) |

`scripts/fetch_artifacts.py` downloads all of it into this checkout and checks every file's SHA-256 against `artifacts_manifest.json`.
| Original GREEN-CODE code / models | [GitHub](https://github.com/Large-scale-Sustainable-Computing-LSC/green-code) (commit `56981c9`) / [Zenodo](https://doi.org/10.5281/zenodo.14543583) |

## Start here

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # exact environment: requirements-lock.txt
bash scripts/make_figures.sh               # Figs. 1, 2, 4 from this repository alone (CPU)
python scripts/fetch_artifacts.py --only outputs   # 0.23 GB of per-sample results
bash scripts/make_figures.sh               # now also Figs. 3 and 5
python scripts/fetch_artifacts.py                  # everything (~16 GB, checksums verified)
```

`make_figures.sh` rebuilds Figs. 1, 2, 3 and 5 of the paper pixel for pixel from the saved results (into
`figures/out/`). Fig. 4 uses Liberation Sans (`apt install fonts-liberation`); without that font the script falls back
to DejaVu Sans with the same layout. All paths are relative to the repository root. Set `GC_ROOT` to use a different
root, and `PYTHON` to choose the interpreter for the shell scripts.

## Folders

| Folder | What it contains | Paper |
|---|---|---|
| `green_code_upstream/` | Our scripts that run the **original GREEN-CODE code**: `train_original_agent.py` retrains its PPO agent, `eval_original_agent_thresholds.py` sweeps the agent's threshold, `codesearchnet_eval.py` loads CodeSearchNet in GREEN-CODE's format. `setup_upstream.sh` adds the original code (commit `56981c9`) here and applies `green-code-changes.patch` (3 small fixes). | RQ1 |
| `rq1_reproduction/` | Reference-implementation runs of fixed exits and the full model (`eval_fixed_exits.py`, `eval_full_model.py`); `results/` holds their outputs and the retrained agent | RQ1, Table II |
| `rq1_further_agents/` | 17 further GREEN-CODE agents (seeds, hyper-parameters, three reward variants) trained by replaying recorded generations through the released reward code (`code/`), their evaluation (`out/`) and summary numbers (`summary/`). Also holds the fp32 low-mantissa-bit energy experiment (`code/fp32_low_bits_energy.py`, RQ4) | RQ1, RQ4 |
| `rq1_rq2_diagnostics/` | Why the agent collapses and why quality drops on new languages: teacher-forced traces and hidden states per exit, policy simulator, gap decomposition, Java (CodeSearchNet) control | RQ1-RQ2, Table III, Figs. 1-2 |
| `rq3_train_once/` | **Our early-exit decoder** (`common.py`, `harness.py`; it reproduces the reference implementation token for token and runs every system in RQ1-RQ3), and the train-once system: anchored self-distillation (`train_anchored.py`), per-exit adapters (`train_adapters.py`), rank-512 decision head (`fit_lowrank_head.py`), controller (`train_controller.py`), PPO-on-features baseline (`ppo_offline.py`), and the generation runs (`run_matrix.py`) | RQ1-RQ3, Tables II, IV, V, Fig. 3 |
| `rq4_kv_cache/` | Cached early-exit decoder (`code/kvdecoder.py`: state propagation, lagged variant), fp16/int8/smaller-model baselines, repeated energy runs, analysis and tables | RQ4, Table VI, Fig. 5 |
| `rq5_partial_completion/` | Partial-function completion benchmark on HumanEval-X (`code/partial_bench.py`), sandboxed test execution, analysis and tables; `data/` lists the items | RQ5, Table VII |
| `rq5_qwen/` | The train-once pipeline ported to Qwen2.5-Coder-1.5B (`code/`), and full-function pass@1 on HumanEval, MultiPL-E and MBPP (`code/eval_passk.py`) | RQ5, Table VIII |
| `figures/` | Scripts for every figure and the linear probes; generated figures go to `figures/out/` | Figs. 1-5 |
| `scripts/` | `fetch_artifacts.py` (download and restore the Hugging Face part), `make_figures.sh` | |
| `tools/` | `install_tools.sh`: Node.js, JDK and javatuples at the versions used to execute tests in RQ5 | RQ5 |

Each research folder holds code and `run.sh`, plus `out/` for results (summaries here, per-sample files on Hugging Face) and
`ckpt/` for weights (Hugging Face).

## Where each result comes from

| Paper element | Produced by | Data |
|---|---|---|
| Table II, reference implementation | `rq1_reproduction/eval_fixed_exits.py`, `eval_full_model.py`; `green_code_upstream/eval_original_agent_thresholds.py` (agent, threshold sweep) | `rq1_reproduction/results/replication/opt_java/` |
| Table II, our decoder; confidence intervals | `rq3_train_once/run_matrix.py`, `analyze_gen.py`; `figures/rq1_ci.py` | `rq3_train_once/out/gen/main/`, `figures/rq1_ci.json` |
| RQ1 retrained agent | `green_code_upstream/train_original_agent.py` (released `env_rand`, PPO, 500k steps, seed 420) | `rq1_reproduction/results/rl_checkpoints/`, `rq1_reproduction/logs/` |
| RQ1, 17 further agents | `rq1_further_agents/run.sh`: `record_pool.py` -> `train_agent.py` (`replay_env.py`; checked by `validate_online.py`, `validate_align.py`) -> `eval_agents.py` -> `analyze_agents.py` -> `summary/code/collect.py` | `rq1_further_agents/ckpt/agents/`, `out/`, `summary/data/numbers.json` |
| Table III, Fig. 1 | `rq1_rq2_diagnostics/collect_layer_states.py`, `analyze.py`; `figures/fig_policies.py` | `rq1_rq2_diagnostics/out/` |
| Fig. 2 (AUC, linear probes) | `rq1_rq2_diagnostics/analyze.py`; `figures/probe.py`, `probe_transfer.py`, `fig_probe.py` | `rq1_rq2_diagnostics/out/hidden_*.npz`, `tf_*.npz` |
| RQ2 gap decomposition | `rq1_rq2_diagnostics/analyze.py`, `eval_java_csn_control.py` | `rq1_rq2_diagnostics/out/diagnostics.json` |
| Table IV and ablations | `rq3_train_once/run.sh`: `train_adapters.py`, `train_anchored.py` (Eq. 3), `collect_features.py`, `fit_lowrank_head.py`, `train_controller.py`, `ppo_offline.py`, `run_matrix.py`, `analyze_gen.py` | `rq3_train_once/ckpt/`, `out/` |
| Table V (forgetting) | `rq3_train_once/eval_offline_all.py` | `rq3_train_once/out/offline_*.json` |
| Fig. 3 | `figures/tradeoff_figures.py` | `rq3_train_once/out/gen/main/` |
| Fig. 4 | `figures/make_arch.py` | |
| Cost of an exit check (0.80, 0.57, 0.21 ms) | `rq3_train_once/benchmark_exit_check.py` | |
| Earliest correct exit (64 % at layer 3) | `rq1_rq2_diagnostics/earliest_correct_exit.py` | `rq1_rq2_diagnostics/out/tf_*.npz` |
| Table VI, Fig. 5 | `rq4_kv_cache/run.sh`: `code/kvdecoder.py`, `run_kv.py`, `run_kv2.py`, `validate_kv.py`, `analyze_kv.py`, `make_tables.py`; `figures/kv_tradeoff_figure.py` | `rq4_kv_cache/out/gen/kv*/` |
| RQ4 residual fp32 energy | `rq1_further_agents/code/fp32_low_bits_energy.py` | `rq1_further_agents/out/fp32_low_bits/` |
| Table VII | `rq5_partial_completion/run.sh`: `code/partial_bench.py`, `eval_partial.py`, `analyze_partial.py`, `make_tables.py` | `rq5_partial_completion/out/` |
| Table VIII, Qwen port | `rq5_qwen/run.sh`: `code/prep_data.py`, `train_anchored_q.py`, `build_controller_q.py`, `kvqwen.py`, `eval_passk.py`, `analyze_qwen.py` | `rq5_qwen/` |

The table scripts write LaTeX tables (into `<folder>/tables/`) identical to Tables VI-VIII of the paper.

## Models and weights (Hugging Face)

| Path after restoring | Content | Licence |
|---|---|---|
| `models_train_once/opt-2.7b-train-once-anchored-fp32/` | Full train-once OPT-2.7B backbone (LoRA r=16 merged) in fp32, the precision of every OPT result | OPT-175B License (non-commercial research) |
| `models_train_once/qwen2.5-coder-1.5b-train-once-anchored-bf16/` | Full train-once Qwen2.5-Coder-1.5B backbone, bf16 | Apache-2.0 |
| `rq3_train_once/ckpt/` | LoRA delta, per-exit adapters, rank-512 decision heads, controllers (3 seeds, with their thresholds), PPO-on-features policies, as loaded by the code | OPT-175B License |
| `rq5_qwen/ckpt/` | The same for Qwen | Apache-2.0 |
| `rq1_reproduction/results/rl_checkpoints/`, `rq1_further_agents/ckpt/agents/` | The RQ1 retrained agent (50 checkpoints) and the 17 further agents | CC BY-NC 4.0 |

The code builds each backbone from the base model plus `lora.pt` (`rq3_train_once/common.load_backbone('anchored:anchored_a5')`,
`rq5_qwen/code/qcommon.load_q('anchored:qanc_a5')`). The merged checkpoints are bit-identical to those builds, and load from the Hub or from the restored folder:

```python
import torch
from transformers import AutoModelForCausalLM
opt = AutoModelForCausalLM.from_pretrained('Hrushik-Hegde/opt-2.7b-train-once-anchored-fp32', torch_dtype=torch.float32)
# Qwen: load in fp32 and cast, as the evaluation code does (this also casts the rotary buffer, loading in bf16 does not)
qwen = AutoModelForCausalLM.from_pretrained('Hrushik-Hegde/qwen2.5-coder-1.5b-train-once-anchored-bf16',
                                            torch_dtype=torch.float32).to(torch.bfloat16)
```

Early exit also needs the per-exit adapters, the rank-512 head and a controller (`rq3_train_once/common.py`, class `ExitOPT`).
Each controller checkpoint stores its thresholds, which `train_controller.py` chose on the Java calibration split. The swept
agreement targets are in `rq3_train_once/sweep/theta_targets.json`. The released GREEN-CODE Java model goes to `models/opt-java/`
(download it from the original Zenodo record).

## Data

No dataset is redistributed. Evaluation uses the first 1001 rows of each test split, preprocessed as in
`rq3_train_once/common.load_codes` (20 % of the file as context, 15 generated tokens). The RQ5 items are in
`rq5_partial_completion/data/`.

| Hugging Face id | Revision used |
|---|---|
| `google/code_x_glue_cc_code_completion_token` (java = javaCorpus) | `54bdbd7ee7e40c7f3c68ba5a5a20ab0b2d38d5b2` |
| `code_search_net` (java, javascript, go, python, php, ruby) | `bd0cf261e357a3eb5c8fba490d23ec1a1cd59555` |
| `THUDM/humaneval-x` | `62c78627f3072a1454fa0cb0184737cafe5e4198` |
| `openai_humaneval` | `7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544` |
| `nuprl/MultiPL-E` | `28441b6024e71d4a1c1c0f6bf171c935cd5a43f2` |
| `google-research-datasets/mbpp` | `4bb6404fdc6cacfda99d4ac4205087b89d32030c` |
| `facebook/opt-2.7b`, `opt-1.3b`, `opt-350m` | `905a4b60…`, `3f5c25d0…`, `08ab08cc…` |
| `Qwen/Qwen2.5-Coder-1.5B`, `-0.5B` | `df3ce67c…`, `8123ea2e…` |

## Re-running experiments

Each research folder's `run.sh` runs its experiments in the order we ran them. RQ1 needs the original code and model
(`green_code_upstream/setup_upstream.sh`, `models/opt-java/`), RQ5 needs `tools/install_tools.sh`. Retraining the
original agent needs the original code's pins (Gymnasium 0.29.1, Stable-Baselines3 2.3.2, TensorBoard 2.18.0;
`green_code_upstream/requirements-agent-training.txt`), because newer Gymnasium versions reject its environment;
`rq1_reproduction/run.sh` runs that step with `$PYTHON_AGENT`. Re-running needs one
NVIDIA GPU. All reported measurements used an RTX 4090, driver 580.65.06, batch size 1 and greedy decoding, except the
RQ1 reference-implementation runs, which used an RTX 4500 Ada. GPU energy is read through Zeus (`ZeusMonitor`, NVML)
around each sample, as in the original, with no other process on the GPU. Absolute joules depend on the GPU, so the
paper compares savings against a baseline measured on the same GPU. The 17 further agents were evaluated in a newer
software stack (full model CodeBLEU 0.395 instead of 0.390).

Not included: the recorded generation pool used to train the 17 further agents (32 GB; `rq1_further_agents/run.sh`
records it again) and optimizer states.

## Licences

* Code: MIT (`LICENSE`). `green_code_upstream/green-code-changes.patch` modifies GREEN-CODE, which is MIT, Copyright (c) 2025 Shashikant Ilager, Lukas Briem, Ivona Brandic (`LICENSES/GREEN-CODE-MIT.txt`).
* Results and figures: CC BY-NC 4.0 (`LICENSES/CC-BY-NC-4.0.txt`). The OPT-175B License also limits outputs of OPT models to non-commercial use.
* OPT-derived weights: OPT-175B License (`LICENSES/OPT-MODEL-LICENSE.md`). "OPT-175B is licensed under the OPT-175B license, Copyright (c) Meta Platforms, Inc. All Rights Reserved."
* Qwen-derived weights: Apache-2.0 (`LICENSES/Apache-2.0.txt`); based on Qwen2.5-Coder-1.5B, Copyright (c) Alibaba Cloud.
* See `NOTICE.md`.

## Citation

See `CITATION.cff`.
