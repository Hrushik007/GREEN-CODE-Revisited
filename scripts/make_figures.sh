#!/bin/bash
set -euo pipefail
GC_ROOT="${GC_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"; export GC_ROOT
PYTHON="${PYTHON:-python}"
export FIG_OUT="$GC_ROOT/figures/out"; mkdir -p "$FIG_OUT"
cd "$GC_ROOT/figures"
"$PYTHON" fig_policies.py "$FIG_OUT/d2_policies.png"
"$PYTHON" fig_probe.py
"$PYTHON" make_arch.py
if [ -d "$GC_ROOT/rq3_train_once/out/gen/main" ]; then
  "$PYTHON" tradeoff_figures.py
else echo "skip Fig. 3: rq3_train_once/out/gen/main missing (python scripts/fetch_artifacts.py --only outputs)"; fi
if [ -d "$GC_ROOT/rq4_kv_cache/out/gen/kv" ]; then
  "$PYTHON" kv_tradeoff_figure.py --tag kv
else echo "skip Fig. 5: rq4_kv_cache/out/gen/kv missing (python scripts/fetch_artifacts.py --only outputs)"; fi
echo "figures in $FIG_OUT"
