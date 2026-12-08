#!/bin/bash
# Exp 3: M* with #1659 (Thinker capture lists to 128) and #1660 (TP all-reduce fused into add +
# RMSNorm) on dba434f05, Thinker on one GPU and at TP2, with vLLM at TP1 and TP2 as controls.
# 3 rounds with the order rotated. Raw results go to raw-x1208 so the Exp 1 and Exp 2 rounds stay untouched.
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --nodelist=efa-0
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=48
#SBATCH --mem=400G
#SBATCH --time=12:00:00
#SBATCH --job-name=gaurav-omni-x1208
#SBATCH --output=/shared/bench-pareto-1204/omni-exp1207/logs/%x-%j.out
set -uo pipefail
X=/shared/bench-pareto-1204/omni-exp1207
OMNI=/shared/bench-pareto-1204/omni
export RAW_ROOT=$X/raw-x1208 MIN_REQ=64 CONC="1 8 16 32 48 64 128"
echo "start $(date -Is) on $(hostname), GPUs $CUDA_VISIBLE_DEVICES"
rot() { local n=$1; shift; local a=("$@") out=(); for i in "${!a[@]}"; do out+=("${a[$(( (i + n) % ${#a[@]} ))]}"); done; echo "${out[*]}"; }
E=(x1208_mstar_1659_1660_tp2 x1207_vllm_tp2 x1208_mstar_1659_1660_1gpu x1207_vllm_tp1)
for r in 1 2 3; do ROUND=$r CONFIGS="$(rot $((r - 1)) "${E[@]}")" RUN_TAG=x1208-r$r bash $OMNI/scripts/run_round.sh; done
echo "done $(date -Is)"
