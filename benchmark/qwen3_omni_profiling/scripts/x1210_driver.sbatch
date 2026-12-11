#!/bin/bash
# Exp 5: where M*'s idle GPU time goes with #1659 and #1660, Thinker on one GPU.
# First a c=64 Nsight trace with NVTX ranges on every worker phase, and the same server's
# MSTAR_PHASE_TIMING log without Nsight. Then the text workload's questions without their
# images, M* against vLLM on one GPU and at TP2, 3 rounds with the order rotated, against
# Exp 3's image runs under the same settings.
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --nodelist=efa-0
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=48
#SBATCH --mem=400G
#SBATCH --time=12:00:00
#SBATCH --job-name=gaurav-omni-x1210
#SBATCH --output=/shared/bench-pareto-1204/omni-exp1207/logs/%x-%j.out
set -uo pipefail
X=/shared/bench-pareto-1204/omni-exp1207
OMNI=/shared/bench-pareto-1204/omni
export RAW_ROOT=$X/raw-x1210 MIN_REQ=64 CONC="1 8 16 32 48 64 128"
echo "start $(date -Is) on $(hostname), GPUs $CUDA_VISIBLE_DEVICES"
CONFIGS="x1210_mstar_1659_1660_1gpu_nvtx x1210_mstar_1659_1660_1gpu_c64_phase" PCONC=64 RUN_TAG=x1210-c64 bash $X/x1207_profile.sh
rot() { local n=$1; shift; local a=("$@") out=(); for i in "${!a[@]}"; do out+=("${a[$(( (i + n) % ${#a[@]} ))]}"); done; echo "${out[*]}"; }
E=(x1210_mstar_1659_1660_1gpu_textonly x1210_vllm_tp1_textonly x1210_mstar_1659_1660_tp2_textonly x1210_vllm_tp2_textonly)
for r in 1 2 3; do ROUND=$r CONFIGS="$(rot $((r - 1)) "${E[@]}")" RUN_TAG=x1210-r$r bash $OMNI/scripts/run_round.sh; done
echo "done $(date -Is)"
