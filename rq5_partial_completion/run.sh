#!/bin/bash
set -euo pipefail
GC_ROOT="${GC_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON="${PYTHON:-python}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
cd "$GC_ROOT/rq5_partial_completion/code"
P="$PYTHON"
echo "== needs tools/install_tools.sh and the Qwen models of rq5_qwen; GPU used by no other process"
echo "== 1. Qwen2.5-Coder systems"
"$P" eval_partial.py --family qwen --configs qbase_full qsmall_full qanc_full qanc_ctrl98 qanc_ctrl95 qanc_ctrl90 qanc_ctrl80 qanc_fix18 qanc_fix13
echo "== 2. OPT systems"
for c in base_full base16_full opt13_full lite_full lite_gc anc_full anc_ctrl90 anc16_ctrl90 \
         opt350_full anc_tgt95 anc_ctrl80 anc16_full lite_fix3 base8_full; do
  "$P" eval_partial.py --family opt --configs $c
done
echo "== 3. summary and tables"
"$P" analyze_partial.py
"$P" make_tables.py
