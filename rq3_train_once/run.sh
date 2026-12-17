#!/bin/bash
set -euo pipefail
GC_ROOT="${GC_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON="${PYTHON:-python}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
cd "$GC_ROOT/rq3_train_once"
P="$PYTHON"
echo "== 1. decoder check against the reference implementation"
"$P" validate_exitopt.py
echo "== 2. per-exit adapters on the frozen pre-trained model"
for chunk in 1 2 3; do
  "$P" train_adapters.py --run lens_java --steps 6000 --save_every 500 --max_steps_this_call 2000
done
echo "== 3. anchored multi-exit self-distillation, lambda = 1 and 5"
for A in 1 5; do
  for chunk in 1 2 3; do
    "$P" train_anchored.py --run anchored_a$A --anchor $A --steps 1500 --save_every 250 --max_steps_this_call 500
  done
done
echo "== 4. exit features, controllers, PPO on features"
"$P" collect_features.py --config lens:lens_java
"$P" collect_features.py --config lite
for c in lite lens_lens_java; do "$P" train_controller.py --config $c; done
for v in input full; do "$P" ppo_offline.py --config lens_lens_java --variant $v; done
for r in anchored_a1 anchored_a5; do
  "$P" collect_features.py --config anchored:$r
  "$P" train_controller.py --config anchored_$r
  "$P" ppo_offline.py --config anchored_$r --variant full
done
CUDA_VISIBLE_DEVICES= "$P" eval_offline_all.py lite lens_lens_java anchored_anchored_a1 anchored_anchored_a5
echo "== 5. rank-512 decision heads and controllers on their features"
"$P" fit_lowrank_head.py
"$P" fit_lowrank_head.py --backbone lite --adapters none --name lite --ranks 512
"$P" fit_lowrank_head.py --backbone base --adapters lens_java --name lens_lens_java --ranks 512
"$P" collect_features.py --config lite --lowrank ckpt/lowrank_lite_r512.pt
"$P" collect_features.py --config lens:lens_java --lowrank ckpt/lowrank_lens_lens_java_r512.pt
"$P" collect_features.py --config anchored:anchored_a5 --lowrank ckpt/lowrank_anchored_anchored_a5_r512.pt
for c in lite_lr lens_lens_java_lr anchored_anchored_a5_lr; do "$P" train_controller.py --config $c; done
"$P" ppo_offline.py --config anchored_anchored_a5_lr --variant full
"$P" ppo_offline.py --config anchored_anchored_a5_lr --variant input
echo "== 6. thresholds: agreement targets and the point matched to the agent's compute"
"$P" sweep/plan_points.py
"$P" matched_theta.py anchored_anchored_a5_lr anchored_a5
echo "== 7. generation without KV cache on the seven language sets"
export ANC_RUN=anchored_a5
"$P" run_matrix.py --configs lite_full lite_gc lite_ctrl90
"$P" run_matrix.py --configs anc_full anc_ctrl90 anc_ctrlmatch anc_ctrl80 anc_conf90 anc_ppofeat
"$P" run_matrix.py --configs base_full lens_ctrl90
"$P" run_matrix.py --configs lite_gcT05 lite_gcT095 lite_gcT098 lite_gcT099 lite_gcT0995 lite_gcT0997
"$P" run_matrix.py --configs lite_fix3 lite_fix5 lite_fix7 lite_fix9 lite_fix11 lite_fix13 lite_fix15 lite_fix19 lite_fix23 lite_fix27 --domains java_xglue
"$P" run_matrix.py --configs anc_tgt50 anc_tgt60 anc_tgt70 anc_tgt85 anc_tgt95 anc_tgt98
echo "== 8. cost of the exit check: full head, rank-512 head, CUDA graph (GPU used by no other process)"
"$P" benchmark_exit_check.py
echo "== 9. summary"
"$P" analyze_gen.py main
