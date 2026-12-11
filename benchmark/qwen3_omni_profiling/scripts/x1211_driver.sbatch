#!/bin/bash
# Exp 6: #1682 (merged), #1688 and #1690 (drafts) on our setup, with the batch cap at 128 in both
# engines. First a short boot check of the new 2-GPU TP2 config (qwen3omni_thinker_tp2_2gpu.yaml),
# falling back to a 1,024-page Thinker KV pool if rank 0 can't hold the default one. Then c=128
# Nsight traces with the Thinker on one GPU, vLLM and M* with all five PRs. Then M* on dba434f05
# with #1659 and #1660, + #1682, + #1688, + #1690, against vLLM, Thinker on one GPU and at TP2 on
# two GPUs, 3 rounds with the order rotated.
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --nodelist=efa-0
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=48
#SBATCH --mem=400G
#SBATCH --time=12:00:00
#SBATCH --job-name=gaurav-omni-x1211
#SBATCH --output=/shared/bench-pareto-1204/omni-exp1207/logs/%x-%j.out
set -uo pipefail
X=/shared/bench-pareto-1204/omni-exp1207
OMNI=/shared/bench-pareto-1204/omni
echo "start $(date -Is) on $(hostname), GPUs $CUDA_VISIBLE_DEVICES"

RAW_ROOT=$X/raw-x1211-smoke MIN_REQ=16 CONC="8" ROUND=0 CONFIGS="x1211_mstar_1690_tp2" RUN_TAG=x1211-smoke bash $OMNI/scripts/run_round.sh
s=$X/raw-x1211-smoke/mstar/cap128-1690/2gpu-tp2/text/c8/r0.summary.json
if python3 -c "import json, sys; d = json.load(open('$s')); sys.exit(0 if d['ok'] > 0 and d['errors'] == 0 else 1)" 2>/dev/null; then
  echo "$(date -Is) TP2 boot check passed with the default Thinker KV pool"
else
  export X1211_TP2_YAML=qwen3omni_x1211_tp2_2gpu_kv1024.yaml
  echo "$(date -Is) TP2 boot check failed, TP2 arms use $X1211_TP2_YAML"
fi

export RAW_ROOT=$X/raw-x1211 MIN_REQ=64 CONC="1 8 16 32 48 64 128"
CONFIGS="x1211_vllm_tp1 x1211_mstar_1690_1gpu" PCONC=128 RUN_TAG=x1211-c128 bash $X/x1207_profile.sh

rot() { local n=$1; shift; local a=("$@") out=(); for i in "${!a[@]}"; do out+=("${a[$(( (i + n) % ${#a[@]} ))]}"); done; echo "${out[*]}"; }
E=(x1211_mstar_base_1gpu x1211_vllm_tp1 x1211_mstar_1682_1gpu x1211_mstar_1688_1gpu x1211_mstar_1690_1gpu
   x1211_mstar_base_tp2 x1211_vllm_tp2 x1211_mstar_1682_tp2 x1211_mstar_1688_tp2 x1211_mstar_1690_tp2)
for r in 1 2 3; do ROUND=$r CONFIGS="$(rot $(( (r - 1) * 3 )) "${E[@]}")" RUN_TAG=x1211-r$r bash $OMNI/scripts/run_round.sh; done
echo "done $(date -Is)"
