#!/bin/bash
# One round: every listed engine config, back to back on the same node and GPUs, each serving
# its whole sweep, then the output checks for the round. Submit with
#   sbatch --export=ALL,ROUND=1,CONFIGS="mstar_default_2gpu vllm-omni_default_2gpu ..." run_round.sh
#SBATCH --partition=main
#SBATCH --nodes=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=48
#SBATCH --mem=400G
#SBATCH --time=23:59:00
#SBATCH --job-name=omni-bench
#SBATCH --output=/shared/bench-pareto-1204/omni/logs/%x-%j.out
set -uo pipefail
export OMNI=/shared/bench-pareto-1204/omni
export W=/workspace/root-bench/omni
: "${ROUND:?}" "${CONFIGS:?}"
RAW_ROOT=${RAW_ROOT:-$OMNI/raw}
CONC=${CONC:-"1 2 4 8 16 32 64 128"}
MIN_REQ=${MIN_REQ:-64}
JOB=${SLURM_JOB_ID:-manual$$}${RUN_TAG:+-$RUN_TAG}
LOGDIR=$OMNI/logs/job-$JOB; mkdir -p $LOGDIR
AUDIO_ROOT=$W/audio/job-$JOB
export SERVER_STATE_DIR=$W/servers-$JOB
export HF_HOME=$W/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
ts() { TZ=America/New_York date '+%F %H:%M:%S %Z'; }
log() { echo "[$(ts)] $*" | tee -a $LOGDIR/events.log; }

# ---- hardware record
mkdir -p $LOGDIR/hw
{
  echo "node: $(hostname)"; echo "job: $JOB"; echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-unset}"
  nvidia-smi --query-gpu=index,uuid,name,driver_version,memory.total,clocks.max.sm,clocks.sm,power.limit --format=csv
  nvidia-smi | head -4
  echo "CUDA toolkit: $(nvcc --version | tail -1)"
  echo "cpus: $(nproc), $(grep -m1 'model name' /proc/cpuinfo)"
  echo "other jobs on node:"; squeue -w $(hostname) -o '%i %j %b %M' 2>/dev/null
} > $LOGDIR/hw/info.txt 2>&1
nvidia-smi -q > $LOGDIR/hw/nvidia-smi-q.txt 2>&1
# physical indices of the GPUs Slurm handed out (CUDA_VISIBLE_DEVICES may hold indices or UUIDs)
PHYS=$(python3 - <<'EOF'
import os, subprocess
vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
rows = [l.split(", ") for l in subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True).splitlines()]
out = []
for v in vis:
    for idx, uuid in rows:
        if v.strip() in (idx, uuid):
            out.append(idx)
print(",".join(out))
EOF
)
echo "physical GPUs: $PHYS" >> $LOGDIR/hw/info.txt
log "round $ROUND on $(hostname) GPUs $PHYS (CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES), configs: $CONFIGS"

# ---- node prep: envs, weights, images
bash $OMNI/scripts/prep_node.sh client mstar >> $LOGDIR/prep.log 2>&1 || { log "prep failed"; exit 1; }
CLIENT_PY=$W/envs/client/venv/bin/python
export PYTHONPATH=$W/envs/mstar/src:$OMNI/scripts

gpu_used_mib() { nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' -v ids=",$PHYS," 'index(ids, ","$1",") {s+=$2} END {print s+0}'; }

free_port() {
  local p=$1
  while ss -ltnH "sport = :$p" | grep -q .; do p=$((p+1)); done
  echo $p
}

POINTS=()
run_config() {
  local cfg=$1
  unset ENGINE ENV ARM LAYOUT LAYOUT_DIR GPUS WORKLOADS HEALTH TIMEOUT CMD PRE_START EXTRA_ENV
  source $OMNI/configs/$cfg.sh
  bash $OMNI/scripts/prep_node.sh $ENV >> $LOGDIR/prep.log 2>&1 || { log "$cfg: env unpack failed"; return; }
  local port; port=$(free_port 18610)
  local cmd=("${CMD[@]/PORT/$port}")
  local name=$ENGINE-r$ROUND
  local slog=$LOGDIR/server-$cfg-r$ROUND.log
  local cache=$W/cache/$ENGINE
  # compile caches (Inductor, Triton, FlashInfer JIT, vLLM's torch.compile cache) are warm
  # across rounds for every engine alike: the first job that starts an engine packs its cache
  # to /shared after the server stops, and a job on another node unpacks it before starting
  if [ ! -d $cache ] && [ -f $OMNI/cache/$ENGINE.tar.zst ]; then
    mkdir -p $W/cache; zstd -dc $OMNI/cache/$ENGINE.tar.zst | tar -C $W/cache -xf -
  fi
  mkdir -p $cache
  log "$cfg: starting on port $port: ${cmd[*]}"
  echo "${cmd[*]}" > $LOGDIR/cmd-$cfg.txt
  local before; before=$(gpu_used_mib)
  (
    source $W/envs/$ENV/venv/bin/activate
    export XDG_CACHE_HOME=$cache FLASHINFER_WORKSPACE_BASE=$cache VLLM_CACHE_ROOT=$cache/vllm \
           TORCHINDUCTOR_CACHE_DIR=$cache/inductor TRITON_CACHE_DIR=$cache/inductor/triton
    for kv in ${EXTRA_ENV:-}; do export "$kv"; done
    [ -n "${PRE_START:-}" ] && eval "$PRE_START"
    cd $W
    bash $OMNI/scripts/server.sh start $name $port --health $HEALTH --timeout $TIMEOUT --log $slog -- "${cmd[@]}"
  ) >> $LOGDIR/events.log 2>&1
  local rc=$?
  if [ $rc -ne 0 ]; then
    log "$cfg: FAILED TO START (rc=$rc); see $slog"
    echo "{\"engine\": \"$ENGINE\", \"arm\": \"$ARM\", \"layout\": \"$LAYOUT\", \"round\": $ROUND, \"what\": \"server failed to start\", \"log\": \"$slog\"}" >> $LOGDIR/failures.jsonl
    bash $OMNI/scripts/server.sh stop $name >> $LOGDIR/events.log 2>&1
    return
  fi
  log "$cfg: ready ($(grep -o "ready on $port after [0-9]*s" $LOGDIR/events.log | tail -1)); GPU MiB in use on ours before/after: $before/$(gpu_used_mib)"
  nvidia-smi > $LOGDIR/hw/nvidia-smi-$cfg-r$ROUND.txt
  for wl in $WORKLOADS; do
    log "$cfg: $wl sweep c=[$CONC]"
    $CLIENT_PY $OMNI/scripts/omni_bench.py --engine $ENGINE --arm $ARM --layout "$LAYOUT" --layout-dir $LAYOUT_DIR \
      --gpus $GPUS --workload $wl --repeat $ROUND --url http://127.0.0.1:$port \
      --manifest $W/data/manifest.jsonl --data-dir $W/data --raw-root $RAW_ROOT --audio-root $AUDIO_ROOT \
      --concurrency $CONC --min-requests $MIN_REQ >> $LOGDIR/client-$cfg-$wl-r$ROUND.log 2>&1
    local crc=$?
    tail -n 40 $LOGDIR/client-$cfg-$wl-r$ROUND.log | grep -E "^\[|ok=|errors:|SWEEP|Error|Traceback" | tail -n 30 >> $LOGDIR/events.log
    if [ $crc -ne 0 ]; then
      log "$cfg: $wl sweep exited $crc"
      echo "{\"engine\": \"$ENGINE\", \"arm\": \"$ARM\", \"layout\": \"$LAYOUT\", \"round\": $ROUND, \"workload\": \"$wl\", \"what\": \"client exited $crc: $(grep -E 'SWEEP_STOPPED|Error' $LOGDIR/client-$cfg-$wl-r$ROUND.log | tail -1 | tr '\"' "'" | cut -c1-300)\", \"log\": \"$LOGDIR/client-$cfg-$wl-r$ROUND.log\"}" >> $LOGDIR/failures.jsonl
    fi
    for d in $RAW_ROOT/$ENGINE/$ARM/$LAYOUT_DIR/$wl/c*; do [ -f $d/r$ROUND.jsonl ] && POINTS+=("$d"); done
    if ! kill -0 "$(cat $SERVER_STATE_DIR/$name.pid 2>/dev/null)" 2>/dev/null; then
      log "$cfg: server died during the $wl sweep; tail of its log follows"; tail -n 30 $slog >> $LOGDIR/events.log
      echo "{\"engine\": \"$ENGINE\", \"arm\": \"$ARM\", \"layout\": \"$LAYOUT\", \"round\": $ROUND, \"workload\": \"$wl\", \"what\": \"server exited during the sweep\", \"log\": \"$slog\"}" >> $LOGDIR/failures.jsonl
      break
    fi
  done
  bash $OMNI/scripts/server.sh stop $name >> $LOGDIR/events.log 2>&1
  for _ in $(seq 60); do [ "$(gpu_used_mib)" -lt 3000 ] && break; sleep 2; done
  log "$cfg: stopped; GPU MiB in use on ours: $(gpu_used_mib)"
  if [ ! -f $OMNI/cache/$ENGINE.tar.zst ]; then
    mkdir -p $OMNI/cache
    tar -C $W/cache -cf - $ENGINE | zstd -q -T16 -3 -o $OMNI/cache/$ENGINE.tar.zst.tmp -f && mv $OMNI/cache/$ENGINE.tar.zst.tmp $OMNI/cache/$ENGINE.tar.zst
    log "$cfg: packed its compile cache to $OMNI/cache/$ENGINE.tar.zst"
  fi
}

for cfg in $CONFIGS; do run_config $cfg; done

# ---- output checks for this round, on this job's GPUs
if [ ${#POINTS[@]} -gt 0 ]; then
  log "quality checks on ${#POINTS[@]} points"
  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES%%,*} $CLIENT_PY $OMNI/scripts/quality.py --points $(printf '%s\n' "${POINTS[@]}" | sort -u) \
    --repeat $ROUND >> $LOGDIR/quality.log 2>&1 || log "quality check exited $?"
  grep -c passed $LOGDIR/quality.log >/dev/null && grep "'passed'" $LOGDIR/quality.log | tail -n 60 >> $LOGDIR/events.log
  # keep the audio next to its point
  for d in $(printf '%s\n' "${POINTS[@]}" | sort -u); do
    rel=${d#$RAW_ROOT/}; e=${rel%%/*}; rest=${rel#*/}; a=${rest%%/*}; rest=${rest#*/}; l=${rest%%/*}
    src=$AUDIO_ROOT/$e/$a/$l/$(basename $d)/r$ROUND
    [ -d $src ] && tar -C $src -cf $d/r${ROUND}_audio.tar . && rm -rf $src
  done
fi
log "round $ROUND done"
