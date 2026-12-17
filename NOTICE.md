# Notices

* **GREEN-CODE** (https://github.com/Large-scale-Sustainable-Computing-LSC/green-code), MIT License,
  Copyright (c) 2025 Shashikant Ilager, Lukas Briem, Ivona Brandic. `green_code_upstream/green-code-changes.patch`
  modifies it, and the scripts in `green_code_upstream/`, `rq1_reproduction/`, `rq1_rq2_diagnostics/` and `rq3_train_once/` import it. Licence text: `LICENSES/GREEN-CODE-MIT.txt`.
* **OPT** (Meta). Model weights derived from OPT-2.7B (Hugging Face: `models_train_once/opt-2.7b-*`, `rq3_train_once/ckpt/`)
  and outputs generated with OPT models are distributed for non-commercial research purposes under the OPT-175B
  License Agreement (`LICENSES/OPT-MODEL-LICENSE.md`).
  "OPT-175B is licensed under the OPT-175B license, Copyright (c) Meta Platforms, Inc. All Rights Reserved."
* **Qwen2.5-Coder** (Alibaba Cloud), Apache License 2.0. Model weights derived from Qwen2.5-Coder-1.5B
  (Hugging Face: `models_train_once/qwen2.5-coder-1.5b-*`, `rq5_qwen/ckpt/`) are distributed under the
  Apache License 2.0 (`LICENSES/Apache-2.0.txt`); they were modified by LoRA fine-tuning (merged) and
  per-exit adapters trained by the authors of this package.
* **Datasets** (CodeXGLUE, CodeSearchNet, HumanEval, HumanEval-X, MultiPL-E, MBPP) are not redistributed; per-sample
  outputs contain short excerpts of their reference code, which remain under the datasets' original terms.
