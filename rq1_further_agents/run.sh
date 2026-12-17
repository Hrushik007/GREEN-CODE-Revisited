#!/bin/bash
set -euo pipefail
GC_ROOT="${GC_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON="${PYTHON:-python}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
AGENTS_ROOT="$GC_ROOT/rq1_further_agents"
A="$AGENTS_ROOT/ckpt/agents"
O="$GC_ROOT/rq1_reproduction/results/rl_checkpoints/opt_java__1787036086__opt_java_ppo"
P="$PYTHON"
cd "$AGENTS_ROOT/code"
echo "== 1. record a replay pool of GREEN-CODE generations (OPT-2.7B Java model, 40000 episodes)"
"$P" record_pool.py --name java_opt --model "$GC_ROOT/models/opt-java"
"$P" make_labels32.py "$AGENTS_ROOT/data/pool_java_opt"
echo "== 2. check that replay reproduces the released environments"
mkdir -p "$AGENTS_ROOT/logs/online_val"
for pol in random agent; do
  (cd "$AGENTS_ROOT/logs/online_val" && "$P" "$AGENTS_ROOT/code/validate_online.py" --stage online --steps 1500 --policy $pol)
  "$P" record_pool_fast.py --name val_$pol --model "$GC_ROOT/models/opt-java" --events "$AGENTS_ROOT/out/online_val/events_$pol.npy"
  "$P" make_labels32.py "$AGENTS_ROOT/data/pool_val_$pol"
  (cd "$AGENTS_ROOT/logs/online_val" && "$P" "$AGENTS_ROOT/code/validate_online.py" --stage replay --policy $pol)
done
"$P" validate_align.py pool_java_opt
echo "== 3. train the 17 agents (CPU)"
train() { "$P" train_agent.py --pool pool_java_opt "$@"; }
for s in 0 1 2 3 4; do train --env rand --seed $s --name rand_s$s; done
for s in 0 1 2; do train --env randfinal --seed $s --name randfinal_s$s; done
train --env rand --seed 0 --lr 2e-4 --name rand_lr2e-4_s0
for s in 0 1 2; do train --env scaled --seed $s --name scaled_s$s; done
train --env rand --seed 0 --ent 0.01 --name rand_ent01_s0
train --env rand --seed 0 --lr 2e-4 --ent 0.01 --name rand_lr2e-4_ent01_s0
for s in 0 1 2; do train --env align --seed $s --name align_s$s; done
echo "== 4. evaluate on Java (GPU)"
args=""
for n in rand_s0 rand_s1 rand_s2 rand_s3 rand_s4 randfinal_s0 randfinal_s1 randfinal_s2 scaled_s0 scaled_s1 scaled_s2 \
         rand_lr2e-4_s0 rand_ent01_s0 rand_lr2e-4_ent01_s0; do args="$args $n=$A/$n/final_model.zip"; done
"$P" eval_agents.py --tag java_agents --agents orig=$O/final_model.zip full=full $args --T 0.6 0.9 0.92
"$P" eval_agents.py --tag java_ckpts --T 0.6 --agents orig50k=$O/model_step_50000.zip orig150k=$O/model_step_150000.zip orig300k=$O/model_step_300000.zip
"$P" eval_agents.py --tag java_align --agents $(for s in 0 1 2; do echo align_s$s=$A/align_s$s/final_model.zip; done) --T 0.6 0.9 0.92
echo "== 5. exit-probability analysis"
"$P" analyze_agents.py --pool pool_java_opt --T 0.9 --out "$AGENTS_ROOT/out/analyze_java.json" --agents \
   orig=$O/final_model.zip orig50k=$O/model_step_50000.zip rand_s0=$A/rand_s0/final_model.zip rand_s3=$A/rand_s3/final_model.zip \
   randfinal_s1=$A/randfinal_s1/final_model.zip scaled_s1=$A/scaled_s1/final_model.zip rand_ent01_s0=$A/rand_ent01_s0/final_model.zip
"$P" analyze_agents.py --pool pool_java_opt --out "$AGENTS_ROOT/out/analyze_align_java.json" \
   --agents $(for s in 0 1 2; do echo align_s$s=$A/align_s$s/final_model.zip; done)
echo "== 6. RQ4: energy of fp32 weights with populated low mantissa bits (GPU)"
"$P" fp32_low_bits_energy.py
echo "== 7. summary"
"$P" "$AGENTS_ROOT/summary/code/collect.py"
