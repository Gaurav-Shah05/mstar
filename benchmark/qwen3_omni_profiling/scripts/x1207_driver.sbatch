#!/bin/bash
# Exp 1 and Exp 2: traces at c=32, then Exp 1 (Thinker on one GPU per engine) and Exp 2
# (Thinker at TP2 on two GPUs), 3 rounds each with the engine order rotated, through the
# campaign's run_round.sh.
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=48
#SBATCH --mem=400G
#SBATCH --time=23:59:00
#SBATCH --job-name=gaurav-omni-x1207
#SBATCH --output=/shared/bench-pareto-1204/omni-exp1207/logs/%x-%j.out
set -uo pipefail
X=/shared/bench-pareto-1204/omni-exp1207
OMNI=/shared/bench-pareto-1204/omni
export RAW_ROOT=$X/raw MIN_REQ=64 CONC="1 8 16 32 48 64 128"
echo "start $(date -Is) on $(hostname), GPUs $CUDA_VISIBLE_DEVICES"
CONFIGS="x1207_mstar_cap64_1gpu x1207_vllm_tp1 x1207_sglang_tp1 x1207_vllm-omni_thinker_tp1 x1207_mstar_cap64_1gpu_phase" bash $X/x1207_profile.sh
rot() { local n=$1; shift; local a=("$@") out=(); for i in "${!a[@]}"; do out+=("${a[$(( (i + n) % ${#a[@]} ))]}"); done; echo "${out[*]}"; }
E1=(x1207_mstar_stock_1gpu x1207_mstar_cap64_1gpu x1207_vllm_tp1 x1207_sglang_tp1 x1207_vllm-omni_thinker_tp1)
E2=(x1207_mstar_cap64_tp2 x1207_vllm_tp2 x1207_sglang_tp2 x1207_vllm-omni_thinker_tp2)
for r in 1 2 3; do ROUND=$r CONFIGS="$(rot $((r - 1)) "${E1[@]}")" RUN_TAG=x1207-e1-r$r bash $OMNI/scripts/run_round.sh; done
for r in 1 2 3; do ROUND=$r CONFIGS="$(rot $((r - 1)) "${E2[@]}")" RUN_TAG=x1207-e2-r$r bash $OMNI/scripts/run_round.sh; done
echo "done $(date -Is)"
