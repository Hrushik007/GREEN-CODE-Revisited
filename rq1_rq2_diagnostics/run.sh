#!/bin/bash
set -euo pipefail
GC_ROOT="${GC_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON="${PYTHON:-python}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
cd "$GC_ROOT/rq1_rq2_diagnostics"
echo "== decoder checks against the reference implementation"
"$PYTHON" check_cache_semantics.py
"$PYTHON" check_cache_infer.py
echo "== pre-trained OPT-2.7B"
"$PYTHON" dl_base.py
echo "== teacher-forced traces and hidden states per exit"
"$PYTHON" collect_layer_states.py --backbone opt-java
"$PYTHON" collect_layer_states.py --backbone opt-base
echo "== Java (CodeSearchNet) control"
"$PYTHON" eval_java_csn_control.py
echo "== policies, AUC, gap decomposition"
"$PYTHON" analyze.py
echo "== earliest correct exit per token"
"$PYTHON" earliest_correct_exit.py
echo "== linear probes (Fig. 2)"
cd "$GC_ROOT/figures"
"$PYTHON" probe.py
"$PYTHON" probe_transfer.py
