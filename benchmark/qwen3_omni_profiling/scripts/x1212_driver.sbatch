#!/bin/bash
# Exp 7. First, c=128 Nsight traces with the Thinker on one GPU:
#   - M* with all five PRs and the Thinker's mixed steps split into decode and prefill kernels
#     (CombinedSplit, as Qwen3.5 and Cosmos3 declare), to see whether the mixed steps' prefill
#     attention was the c=128 gap;
#   - M* with #1688 but not #1690, node-level graph tracing, to see whether the Nsight crash needs #1690;
#   - M* with all five PRs, graph-level tracing, to see whether node-level tracing sets the crash off;
#   - M* with all five PRs, node-level tracing and CUDA_LAUNCH_BLOCKING=1, to name the faulting launch.
# Then every engine at the 128 cap, Thinker on one GPU and at TP2 on two GPUs, 3 rounds rotated:
# M* with all five PRs with and without the split, vLLM, SGLang and vLLM-Omni.
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --nodelist=efa-0
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=48
#SBATCH --mem=400G
#SBATCH --time=12:00:00
#SBATCH --job-name=gaurav-omni-x1212
#SBATCH --output=/shared/bench-pareto-1204/omni-exp1207/logs/%x-%j.out
set -uo pipefail
X=/shared/bench-pareto-1204/omni-exp1207
OMNI=/shared/bench-pareto-1204/omni
echo "start $(date -Is) on $(hostname), GPUs $CUDA_VISIBLE_DEVICES"
f=$X/mstar-x1212-split/mstar/model/qwen3_omni/qwen3_omni_model.py
for i in $(seq 1 80); do grep -q THINKER_MIXED_SPLIT $f 2>/dev/null && break; sleep 15; done
grep -q THINKER_MIXED_SPLIT $f || { echo "split tree not ready"; exit 1; }
export MIN_REQ=64
CONFIGS="x1212_mstar_split_1gpu x1212_mstar_1688_1gpu_trace" PCONC=128 PDISCARD=128 PCAPTURE=768 RUN_TAG=x1212-c128-node bash $X/x1212_profile.sh
NSYS_GRAPH_TRACE=graph CONFIGS="x1212_mstar_1690_1gpu_graphtrace" PCONC=128 PDISCARD=128 PCAPTURE=768 RUN_TAG=x1212-c128-graph bash $X/x1212_profile.sh
CONFIGS="x1212_mstar_1690_1gpu_lb" PCONC=128 PDISCARD=128 PCAPTURE=768 RUN_TAG=x1212-c128-lb bash $X/x1212_profile.sh

export RAW_ROOT=$X/raw-x1212 CONC="1 8 16 32 48 64 128"
rot() { local n=$1; shift; local a=("$@") out=(); for i in "${!a[@]}"; do out+=("${a[$(( (i + n) % ${#a[@]} ))]}"); done; echo "${out[*]}"; }
E=(x1212_mstar_split_1gpu x1211_vllm_tp1 x1211_mstar_1690_1gpu x1212_sglang_tp1 x1212_vllm-omni_tp1
   x1212_mstar_split_tp2 x1211_vllm_tp2 x1211_mstar_1690_tp2 x1212_sglang_tp2 x1212_vllm-omni_tp2)
for r in 1 2 3; do ROUND=$r CONFIGS="$(rot $(( (r - 1) * 3 )) "${E[@]}")" RUN_TAG=x1212-r$r bash $OMNI/scripts/run_round.sh; done
echo "done $(date -Is)"
