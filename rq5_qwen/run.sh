#!/bin/bash
set -euo pipefail
GC_ROOT="${GC_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON="${PYTHON:-python}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export PYTHONPATH="$GC_ROOT/tools/pylib${PYTHONPATH:+:$PYTHONPATH}"
cd "$GC_ROOT/rq5_qwen/code"
P="$PYTHON"
echo "== needs tools/install_tools.sh (Node.js, JDK) for executing JavaScript and Java tests"
echo "== 1. Java training/calibration data"
"$P" prep_data.py
echo "== 2. anchored multi-exit self-distillation of Qwen2.5-Coder-1.5B"
"$P" train_anchored_q.py --run qanc_a5
echo "== 3. rank-512 decision head and controller (three seeds)"
"$P" build_controller_q.py --run qanc_a5
echo "== 4. pass@1 on HumanEval and MBPP"
for c in qbase_full qsmall_full qanc_full qanc_ctrl98 qanc_ctrl95 qanc_ctrl90 qanc_ctrl80 qanc_fix18 qanc_fix13 qanc_ctrl70 qanc_ctrl90s1 qanc_ctrl90s2; do
  "$P" eval_passk.py --configs $c
done
echo "== 5. pass@1 on MultiPL-E HumanEval in JavaScript and Java"
for c in qbase_full qsmall_full qanc_full qanc_ctrl98 qanc_ctrl90; do
  "$P" eval_passk.py --configs $c --benches humaneval_js humaneval_java
done
echo "== 6. summary"
"$P" analyze_qwen.py
