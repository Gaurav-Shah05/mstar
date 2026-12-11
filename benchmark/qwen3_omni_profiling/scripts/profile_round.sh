#!/bin/bash
# Kernel check for the same-kernel arm (SAME_KERNEL_BRIEF.md, rule 5). Each listed config's server
# is traced from launch by Nsight Systems (CUDA trace, kernels inside CUDA graphs one by one).
# Starting a trace on a running server crashed vLLM-Omni and stalled M* in the ASR and TTS
# categories' kernel checks, so the trace runs from launch and only a window counts: a discarded
# pass of 32 requests at c=8, then a captured pass of 64 requests at c=8, whose wall-clock window
# scripts/kern_window.py cuts out of the export. The top kernels by time go to
# same_kernel/<engine>_kernels.md. Nothing here is a measured point.
# Run from a control/queue line: CONFIGS="..." RUN_TAG=... bash profile_round.sh
set -uo pipefail
export OMNI=/shared/bench-pareto-1204/omni
export W=/workspace/root-bench/omni
: "${CONFIGS:?}"
JOB=${SLURM_JOB_ID:-manual$$}${RUN_TAG:+-$RUN_TAG}
LOGDIR=$OMNI/logs/job-$JOB; mkdir -p $LOGDIR/hw $OMNI/same_kernel/csv
REP=$W/nsys-$JOB; mkdir -p $REP
export HF_HOME=$W/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
ts() { TZ=America/New_York date '+%F %H:%M:%S %Z'; }
log() { echo "[$(ts)] $*" | tee -a $LOGDIR/events.log; }
{ echo "node: $(hostname)"; echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-unset}"; nvidia-smi | head -4; nsys --version; } > $LOGDIR/hw/info.txt 2>&1
nvidia-smi -q > $LOGDIR/hw/nvidia-smi-q.txt 2>&1
bash $OMNI/scripts/prep_node.sh client mstar >> $LOGDIR/prep.log 2>&1 || { log "prep failed"; exit 1; }
CLIENT_PY=$W/envs/client/venv/bin/python
export PYTHONPATH=$W/envs/mstar/src:$OMNI/scripts
free_port() { local p=$1; while ss -ltnH "sport = :$p" | grep -q .; do p=$((p+1)); done; echo $p; }
gpu_busy() { nvidia-smi --query-compute-apps=pid --format=csv,noheader -i ${CUDA_VISIBLE_DEVICES} 2>/dev/null | grep -q .; }
for cfg in $CONFIGS; do
  unset ENGINE ENV ARM LAYOUT LAYOUT_DIR GPUS WORKLOADS HEALTH TIMEOUT CMD PRE_START EXTRA_ENV
  source $OMNI/configs/$cfg.sh
  bash $OMNI/scripts/prep_node.sh $ENV >> $LOGDIR/prep.log 2>&1 || { log "$cfg: env unpack failed"; continue; }
  port=$(free_port 18610)
  cmd=("${CMD[@]/PORT/$port}")
  sess=omniprof${ENGINE//-/}$$; slog=$LOGDIR/server-$cfg-prof.log; rep=$REP/$cfg
  cache=$W/cache/$ENGINE; mkdir -p $cache
  log "$cfg: starting under nsys on port $port: ${cmd[*]}"
  (
    source $W/envs/$ENV/venv/bin/activate
    export XDG_CACHE_HOME=$cache FLASHINFER_WORKSPACE_BASE=$cache VLLM_CACHE_ROOT=$cache/vllm \
           TORCHINDUCTOR_CACHE_DIR=$cache/inductor TRITON_CACHE_DIR=$cache/inductor/triton
    for kv in ${EXTRA_ENV:-}; do export "$kv"; done
    cd $W
    exec setsid nsys profile --session-new=$sess --kill=none --trace=cuda --cuda-graph-trace=node --sample=none \
      --cpuctxsw=none --trace-fork-before-exec=true --output=$rep --force-overwrite=true "${cmd[@]}"
  ) > $slog 2>&1 < /dev/null &
  spid=$!
  t0=$(date +%s); ok=0
  while [ $(( $(date +%s) - t0 )) -lt $TIMEOUT ]; do
    curl -sf -o /dev/null http://127.0.0.1:$port$HEALTH && { ok=1; break; }
    kill -0 $spid 2>/dev/null || break
    sleep 5
  done
  if [ $ok -ne 1 ]; then
    log "$cfg: not healthy under nsys; tail of its log follows"; tail -n 30 $slog >> $LOGDIR/events.log
    nsys shutdown --session=$sess >/dev/null 2>&1; kill -TERM -$spid 2>/dev/null; sleep 10; kill -KILL -$spid 2>/dev/null
    continue
  fi
  log "$cfg: healthy after $(( $(date +%s) - t0 )) s under nsys"
  wl=${WORKLOADS%% *}
  client() {  # $1 requests, $2 repeat index (0 discarded, 1 captured)
    $CLIENT_PY $OMNI/scripts/omni_bench.py --engine $ENGINE --arm $ARM --layout "$LAYOUT" --layout-dir $LAYOUT_DIR \
      --gpus $GPUS --workload $wl --repeat $2 --url http://127.0.0.1:$port --manifest $W/data/manifest.jsonl \
      --data-dir $W/data --raw-root $OMNI/same_kernel/prof_raw --audio-root $W/audio/prof-$JOB \
      --concurrency 8 --min-requests $1 >> $LOGDIR/client-$cfg-prof.log 2>&1
    grep -E 'ok=' $LOGDIR/client-$cfg-prof.log | tail -n 1 >> $LOGDIR/events.log
  }
  client 32 0
  T0=$(date +%s%N)
  client 64 1
  T1=$(date +%s%N)
  log "$cfg: captured pass done ($wl, c=8), stopping the trace"
  nsys stop --session=$sess >> $LOGDIR/events.log 2>&1
  nsys shutdown --session=$sess >/dev/null 2>&1
  kill -TERM -$spid 2>/dev/null; for _ in $(seq 30); do kill -0 $spid 2>/dev/null || break; sleep 2; done; kill -KILL -$spid 2>/dev/null
  for _ in $(seq 60); do gpu_busy || break; sleep 2; done
  log "$cfg: server stopped, report $(ls -la $rep.nsys-rep 2>&1 | awk '{print $5, $9}')"
  if [ -f $rep.nsys-rep ]; then
    nsys export --type sqlite --force-overwrite=true --output $rep.sqlite $rep.nsys-rep > /dev/null 2>&1
    python3 $OMNI/scripts/kern_window.py --sqlite $rep.sqlite --t0 $T0 --t1 $T1 --out $OMNI/same_kernel/csv/${ENGINE}_cuda_gpu_kern_sum.csv \
      && python3 $OMNI/scripts/kernel_table.py $OMNI/same_kernel/csv/${ENGINE}_cuda_gpu_kern_sum.csv "$ENGINE" "$cfg" "$wl" \
           > $OMNI/same_kernel/${ENGINE}_kernels.md && log "$cfg: wrote same_kernel/${ENGINE}_kernels.md"
  fi
done
log "kernel check done"
