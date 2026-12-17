#!/bin/bash
set -euo pipefail
GC_ROOT="${GC_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON="${PYTHON:-python}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export PYTHONPATH="$GC_ROOT/tools/pylib${PYTHONPATH:+:$PYTHONPATH}"
cd "$GC_ROOT/rq4_kv_cache/code"
P="$PYTHON"
run() { echo "-- $*"; "$P" run_kv.py "$@"; }
echo "== 1. cached decoder: check against Hugging Face cached generation"
"$P" validate_kv.py
echo "== 2. references: pre-trained, anchored and Java fine-tuned models; fp16, int8, OPT-1.3B, OPT-350M"
for c in base_full anc_full lite_full base16_full opt13_full opt350_full base8_full; do run --configs $c; done
echo "== 3. train-once system, agreement target swept"
"$P" plan_lite_targets.py
run --configs anc_ctrl90 anc_ctrl80 anc_tgt95 anc_tgt98 anc_tgt85 anc_tgt70 anc_tgt50 anc_ctrlmatch
echo "== 4. GREEN-CODE agent, threshold swept"
run --configs lite_gc lite_gcT05 lite_gcT098 lite_gcT0995 lite_gcT0997
echo "== 5. fixed exits"
run --configs lite_fix3 lite_fix15
run --configs anc_fix7 anc_fix15
echo "== 6. controller on the Java fine-tuned backbone"
run --configs lite_ctrl90 lite_ctrl80 lite_tgt70 lite_tgt50
echo "== 7. controller seeds"
run --configs anc_ctrl90s1 anc_ctrl90s2 anc_ctrl80s1 anc_ctrl80s2
echo "== 8. early exit on top of fp16"
run --configs anc16_full anc16_ctrl90 anc16_ctrl80
echo "== 9. repeated energy measurements"
for r in 2 3; do for c in base_full anc_ctrl90 lite_gc; do
  run --tag kv_rep$r --domains java_xglue javascript_csn python_csn --configs $c
done; done
echo "== 10. lagged exit checks"
"$P" run_kv2.py --configs anc_ctrl90a anc_ctrl80a anc_tgt95a anc_tgt70a anc_tgt98a
"$P" run_kv2.py --configs anc16_ctrl90a anc16_ctrl80a
echo "== 11. summary and tables (Fig. 5: figures/kv_tradeoff_figure.py)"
"$P" analyze_kv.py --tag kv
"$P" make_tables.py
