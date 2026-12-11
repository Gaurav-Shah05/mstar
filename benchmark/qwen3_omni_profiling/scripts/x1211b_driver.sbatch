#!/bin/bash
# Exp 6 traces, second try, after the sweeps. The first c=128 traces failed: vLLM ran out of memory
# under Nsight at its default 0.9 of the GPU, and M* with all five PRs crashed with a CUDA launch
# failure under Nsight. vLLM now takes 0.85. M* with all five PRs is retried, then M* with #1682
# only, to see whether the crash follows #1688 and #1690.
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --nodelist=efa-0
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=48
#SBATCH --mem=400G
#SBATCH --time=3:00:00
#SBATCH --job-name=gaurav-omni-x1211b
#SBATCH --output=/shared/bench-pareto-1204/omni-exp1207/logs/%x-%j.out
set -uo pipefail
X=/shared/bench-pareto-1204/omni-exp1207
echo "start $(date -Is) on $(hostname), GPUs $CUDA_VISIBLE_DEVICES"
export MIN_REQ=64
CONFIGS="x1211_vllm_tp1_prof x1211_mstar_1690_1gpu x1211_mstar_1682_1gpu" PCONC=128 PDISCARD=128 PCAPTURE=768 RUN_TAG=x1211b-c128 bash $X/x1207_profile.sh
echo "done $(date -Is)"
