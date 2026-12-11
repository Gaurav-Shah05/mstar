#!/bin/bash
# Exp 7 follow-up, after the sweeps, Thinker on one GPU at c=128:
#   - M* with all five PRs under node-level tracing, no launch blocking, on this job's GPUs:
#     does the Nsight crash come back without CUDA_LAUNCH_BLOCKING?
#   - The split build with NVTX ranges, to attribute the 240 us paged prefill calls to the walk
#     that launches them.
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --nodelist=efa-0
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=48
#SBATCH --mem=400G
#SBATCH --time=3:00:00
#SBATCH --job-name=gaurav-omni-x1212b
#SBATCH --output=/shared/bench-pareto-1204/omni-exp1207/logs/%x-%j.out
set -uo pipefail
X=/shared/bench-pareto-1204/omni-exp1207
echo "start $(date -Is) on $(hostname), GPUs $CUDA_VISIBLE_DEVICES"
export MIN_REQ=64
CONFIGS="x1212_mstar_1690_1gpu_retry x1212_mstar_split_1gpu_nvtx" PCONC=128 PDISCARD=128 PCAPTURE=768 RUN_TAG=x1212b-c128 bash $X/x1212_profile.sh
echo "done $(date -Is)"
