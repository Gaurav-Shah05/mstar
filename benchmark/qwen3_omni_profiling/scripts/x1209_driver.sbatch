#!/bin/bash
# Exp 4: same-kernel settings with #1659 and #1660, Thinker on one GPU, M* against vLLM, 3 rounds
# with the order rotated. Then Nsight traces at c=64 of both engines with same-kernel and matched settings.
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --nodelist=efa-0
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=48
#SBATCH --mem=400G
#SBATCH --time=12:00:00
#SBATCH --job-name=gaurav-omni-x1209
#SBATCH --output=/shared/bench-pareto-1204/omni-exp1207/logs/%x-%j.out
set -uo pipefail
X=/shared/bench-pareto-1204/omni-exp1207
OMNI=/shared/bench-pareto-1204/omni
export RAW_ROOT=$X/raw-x1209 MIN_REQ=64 CONC="1 8 16 32 48 64 128"
echo "start $(date -Is) on $(hostname), GPUs $CUDA_VISIBLE_DEVICES"
rot() { local n=$1; shift; local a=("$@") out=(); for i in "${!a[@]}"; do out+=("${a[$(( (i + n) % ${#a[@]} ))]}"); done; echo "${out[*]}"; }
E=(x1209_mstar_1659_1660_sk_1gpu x1209_vllm_sk_1gpu)
for r in 1 2 3; do ROUND=$r CONFIGS="$(rot $((r - 1)) "${E[@]}")" RUN_TAG=x1209-r$r bash $OMNI/scripts/run_round.sh; done
CONFIGS="x1209_mstar_1659_1660_sk_1gpu x1209_vllm_sk_1gpu x1209_mstar_1659_1660_1gpu_c64 x1209_vllm_tp1_c64" PCONC=64 RUN_TAG=x1209-c64 bash $X/x1207_profile.sh
echo "done $(date -Is)"
