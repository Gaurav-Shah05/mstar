#!/bin/bash
# Nsight traces of the text workload at one concurrency, for the GPU busy/idle split.
# Each server is traced from launch (attaching later crashed vLLM-Omni and stalled M* in the
# campaign). A discarded pass warms the server, then a captured pass is the window.
# A config whose name ends in _phase runs without nsys, for M*'s MSTAR_PHASE_TIMING log.
#   CONFIGS="..." PCONC=32 bash x1207_profile.sh
set -uo pipefail
export OMNI=/shared/bench-pareto-1204/omni
export W=/workspace/root-bench/omni
X=/shared/bench-pareto-1204/omni-exp1207
: "${CONFIGS:?}"
PCONC=${PCONC:-32}; PDISCARD=${PDISCARD:-128}; PCAPTURE=${PCAPTURE:-512}
JOB=${SLURM_JOB_ID:-manual$$}-prof${RUN_TAG:+-$RUN_TAG}
LOGDIR=$X/logs/job-$JOB; mkdir -p $LOGDIR/hw $X/nsys $X/csv $X/idle
REP=$W/nsys-x1207-$JOB; mkdir -p $REP
export SERVER_STATE_DIR=$W/servers-$JOB
export HF_HOME=$W/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
ts() { TZ=America/New_York date '+%F %H:%M:%S %Z'; }
log() { echo "[$(ts)] $*" | tee -a $LOGDIR/events.log; }
{ echo "node: $(hostname)"; echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-unset}"; nvidia-smi | head -4; nsys --version; } > $LOGDIR/hw/info.txt 2>&1
bash $OMNI/scripts/prep_node.sh client mstar >> $LOGDIR/prep.log 2>&1 || { log "prep failed"; exit 1; }
CLIENT_PY=$W/envs/client/venv/bin/python
export PYTHONPATH=$W/envs/mstar/src:$OMNI/scripts
free_port() { local p=$1; while ss -ltnH "sport = :$p" | grep -q .; do p=$((p+1)); done; echo $p; }
gpus_busy() { nvidia-smi --query-compute-apps=pid --format=csv,noheader -i $JOBGPUS 2>/dev/null | grep -q .; }
JOBGPUS=$CUDA_VISIBLE_DEVICES

for cfg in $CONFIGS; do
  export CUDA_VISIBLE_DEVICES=$JOBGPUS
  unset ENGINE ENV ARM LAYOUT LAYOUT_DIR GPUS WORKLOADS HEALTH TIMEOUT CMD PRE_START EXTRA_ENV
  source $OMNI/configs/$cfg.sh
  bash $OMNI/scripts/prep_node.sh $ENV >> $LOGDIR/prep.log 2>&1 || { log "$cfg: env unpack failed"; continue; }
  port=$(free_port 18610)
  cmd=("${CMD[@]/PORT/$port}")
  sess=x1207${ENGINE//-/}$$; slog=$LOGDIR/server-$cfg.log; rep=$REP/$cfg
  cache=$W/cache/$ENGINE; mkdir -p $cache
  use_nsys=1; [[ $cfg == *_phase ]] && use_nsys=0
  log "$cfg: starting (nsys=$use_nsys) on port $port: ${cmd[*]}"
  (
    source $W/envs/$ENV/venv/bin/activate
    export XDG_CACHE_HOME=$cache FLASHINFER_WORKSPACE_BASE=$cache VLLM_CACHE_ROOT=$cache/vllm \
           TORCHINDUCTOR_CACHE_DIR=$cache/inductor TRITON_CACHE_DIR=$cache/inductor/triton
    for kv in ${EXTRA_ENV:-}; do export "$kv"; done
    [ -n "${PRE_START:-}" ] && eval "$PRE_START"
    echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES PYTHONPATH=$PYTHONPATH"
    cd $W
    if [ $use_nsys -eq 1 ]; then
      exec setsid nsys profile --session-new=$sess --kill=none --trace=cuda,nvtx --cuda-graph-trace=${NSYS_GRAPH_TRACE:-node} --sample=none \
        --cpuctxsw=none --trace-fork-before-exec=true --output=$rep --force-overwrite=true "${cmd[@]}"
    else
      exec setsid "${cmd[@]}"
    fi
  ) > $slog 2>&1 < /dev/null &
  spid=$!
  t0=$(date +%s); ok=0
  while [ $(( $(date +%s) - t0 )) -lt $TIMEOUT ]; do
    curl -sf -o /dev/null http://127.0.0.1:$port$HEALTH && { ok=1; break; }
    kill -0 $spid 2>/dev/null || break
    sleep 5
  done
  if [ $ok -ne 1 ]; then
    log "$cfg: not healthy; tail of its log follows"; tail -n 30 $slog >> $LOGDIR/events.log
    [ $use_nsys -eq 1 ] && nsys shutdown --session=$sess >/dev/null 2>&1
    kill -TERM -$spid 2>/dev/null; sleep 10; kill -KILL -$spid 2>/dev/null
    for _ in $(seq 60); do gpus_busy || break; sleep 2; done
    continue
  fi
  log "$cfg: healthy after $(( $(date +%s) - t0 )) s"
  client() {
    $CLIENT_PY $OMNI/scripts/omni_bench.py --engine $ENGINE --arm $ARM --layout "$LAYOUT" --layout-dir $LAYOUT_DIR \
      --gpus $GPUS --workload text --repeat $2 --url http://127.0.0.1:$port --manifest $W/data/manifest.jsonl \
      --data-dir $W/data --raw-root $X/prof_raw --audio-root $W/audio/x1207-$JOB \
      --concurrency $PCONC --min-requests $1 >> $LOGDIR/client-$cfg.log 2>&1
    grep -E 'ok=' $LOGDIR/client-$cfg.log | tail -n 1 >> $LOGDIR/events.log
  }
  client $PDISCARD 0
  T0=$(date +%s%N); client $PCAPTURE 1; T1=$(date +%s%N)
  echo "$T0 $T1" > $X/nsys/$cfg.window
  log "$cfg: captured pass done (text, c=$PCONC, $PCAPTURE requests)"
  [ $use_nsys -eq 1 ] && { nsys stop --session=$sess >> $LOGDIR/events.log 2>&1; nsys shutdown --session=$sess >/dev/null 2>&1; }
  kill -TERM -$spid 2>/dev/null; for _ in $(seq 30); do kill -0 $spid 2>/dev/null || break; sleep 2; done; kill -KILL -$spid 2>/dev/null
  for _ in $(seq 60); do gpus_busy || break; sleep 2; done
  raw=$X/prof_raw/$ENGINE/$ARM/$LAYOUT_DIR/text/c$PCONC/r1.jsonl
  if [ $use_nsys -eq 1 ] && [ -f $rep.nsys-rep ]; then
    nsys export --type sqlite --force-overwrite=true --output $rep.sqlite $rep.nsys-rep > /dev/null 2>&1
    python3 $OMNI/scripts/kern_window.py --sqlite $rep.sqlite --t0 $T0 --t1 $T1 --out $X/csv/${cfg}_kern.csv >> $LOGDIR/events.log 2>&1
    python3 $X/idle.py --sqlite $rep.sqlite --t0 $T0 --t1 $T1 --raw $raw > $X/idle/$cfg.json 2>> $LOGDIR/events.log
    cp $rep.nsys-rep $rep.sqlite $X/nsys/
    log "$cfg: trace, kernel table and busy/idle split saved"
  fi
  [ $use_nsys -eq 0 ] && cp $slog $X/idle/$cfg-server.log && log "$cfg: phase timing log saved"
done
log "profiling done"
