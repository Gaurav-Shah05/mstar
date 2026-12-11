#!/bin/bash
# Exp 8: the stack through #1697 (#1688 vision packing, #1690 2,048-token budget, #1695 mixed-step
# split, #1696 vision blocks compiled, #1697 H200 MoE tiles), on dba434f05 with #1659, #1660 and #1682,
# against vLLM and SGLang, every engine capped at 128 in flight, Thinker on one GPU and at TP2 on two
# GPUs (qwen3omni_thinker_tp2_2gpu.yaml), 3 rounds with the order rotated.
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --nodelist=efa-0
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=48
#SBATCH --mem=400G
#SBATCH --time=8:00:00
#SBATCH --job-name=gaurav-omni-x1213
#SBATCH --output=/shared/bench-pareto-1204/omni-exp1207/logs/%x-%j.out
set -uo pipefail
X=/shared/bench-pareto-1204/omni-exp1207
OMNI=/shared/bench-pareto-1204/omni
echo "start $(date -Is) on $(hostname), GPUs $CUDA_VISIBLE_DEVICES"
for i in $(seq 1 80); do grep -q RSYNC_DONE $X/x1213/rsync.log 2>/dev/null && break; sleep 15; done
grep -q RSYNC_DONE $X/x1213/rsync.log || { echo "stack tree not ready"; exit 1; }
export RAW_ROOT=$X/raw-x1213 MIN_REQ=64 CONC="1 8 16 32 48 64 128"
rot() { local n=$1; shift; local a=("$@") out=(); for i in "${!a[@]}"; do out+=("${a[$(( (i + n) % ${#a[@]} ))]}"); done; echo "${out[*]}"; }
E=(x1213_mstar_stack_1gpu x1211_vllm_tp1 x1212_sglang_tp1 x1213_mstar_stack_tp2 x1211_vllm_tp2 x1212_sglang_tp2)
for r in 1 2 3; do ROUND=$r CONFIGS="$(rot $(( (r - 1) * 2 )) "${E[@]}")" RUN_TAG=x1213-r$r bash $OMNI/scripts/run_round.sh; done
echo "done $(date -Is)"
