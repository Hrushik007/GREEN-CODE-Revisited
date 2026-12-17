#!/bin/bash
set -euo pipefail
GC_ROOT="${GC_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON="${PYTHON:-python}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
O="$GC_ROOT/rq1_reproduction/results/rl_checkpoints/opt_java__1787036086__opt_java_ppo/final_model"
echo "== RQ1 reference implementation: needs green_code_upstream/setup_upstream.sh and models/opt-java"
cd "$GC_ROOT/rq1_reproduction"
echo "== fixed exits 3 to 27 (the reference code cannot run layer 31 in its infer_ee mode; eval_full_model.py evaluates it)"
"$PYTHON" eval_fixed_exits.py || test -f "$GC_ROOT/rq1_reproduction/results/replication/opt_java/eval_exit_27.json"
echo "== full model (layer 31) and merge"
"$PYTHON" eval_full_model.py
cd "$GC_ROOT/green_code_upstream"
echo "== retrain the GREEN-CODE agent (released env_rand, PPO, 500k steps, seed 420)"
echo "   needs the original pins: PYTHON_AGENT=<python of an environment with green_code_upstream/requirements-agent-training.txt>"
"${PYTHON_AGENT:-$PYTHON}" train_original_agent.py
echo "== threshold sweep of the agent used in the paper"
"$PYTHON" eval_original_agent_thresholds.py "$O"
"$PYTHON" plot_original_agent_thresholds.py
