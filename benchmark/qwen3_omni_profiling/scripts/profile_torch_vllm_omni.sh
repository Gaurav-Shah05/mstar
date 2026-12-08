#!/bin/bash
# Kernel check for vLLM-Omni in the same-kernel arm with its own torch profiler (CUPTI reports the
# kernels a CUDA graph replay launches one by one): a discarded pass of 16 speech requests at c=8,
# then /start_profile, a captured pass of 16, /stop_profile. Kernel totals from the stages' chrome
# traces go to same_kernel/vllm-omni_kernels.md. Nothing here is a measured point.
set -uo pipefail
export OMNI=/shared/bench-pareto-1204/omni W=/workspace/root-bench/omni
JOB=${SLURM_JOB_ID:-manual$$}${RUN_TAG:+-$RUN_TAG}
LOGDIR=$OMNI/logs/job-$JOB; mkdir -p $LOGDIR/hw
export SERVER_STATE_DIR=$W/servers-$JOB HF_HOME=$W/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
ts() { TZ=America/New_York date '+%F %H:%M:%S %Z'; }
log() { echo "[$(ts)] $*" | tee -a $LOGDIR/events.log; }
{ echo "node: $(hostname)"; echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-unset}"; nvidia-smi | head -4; } > $LOGDIR/hw/info.txt 2>&1
bash $OMNI/scripts/prep_node.sh client mstar vllm-omni >> $LOGDIR/prep.log 2>&1 || { log "prep failed"; exit 1; }
CLIENT_PY=$W/envs/client/venv/bin/python
export PYTHONPATH=$W/envs/mstar/src:$OMNI/scripts
source $OMNI/configs/vllm-omni_samekernel_2gpu_prof.sh
rm -rf $W/torchprof-vllm-omni; mkdir -p $W/torchprof-vllm-omni
port=18610; while ss -ltnH "sport = :$port" | grep -q .; do port=$((port+1)); done
cmd=("${CMD[@]/PORT/$port}"); name=prof-vllm-omni; slog=$LOGDIR/server-vllm-omni-torchprof.log; cache=$W/cache/vllm-omni
log "starting: ${cmd[*]}"
( source $W/envs/vllm-omni/venv/bin/activate
  export XDG_CACHE_HOME=$cache FLASHINFER_WORKSPACE_BASE=$cache VLLM_CACHE_ROOT=$cache/vllm TORCHINDUCTOR_CACHE_DIR=$cache/inductor TRITON_CACHE_DIR=$cache/inductor/triton
  for kv in ${EXTRA_ENV:-}; do export "$kv"; done
  cd $W; bash $OMNI/scripts/server.sh start $name $port --health $HEALTH --timeout $TIMEOUT --log $slog -- "${cmd[@]}" ) >> $LOGDIR/events.log 2>&1 || { log "server failed to start"; bash $OMNI/scripts/server.sh stop $name; exit 1; }
client() { $CLIENT_PY $OMNI/scripts/omni_bench.py --engine vllm-omni --arm samekernel --layout "2 GPU" --layout-dir 2gpu --gpus 2 \
  --workload speech --repeat $1 --url http://127.0.0.1:$port --manifest $W/data/manifest.jsonl --data-dir $W/data \
  --raw-root $OMNI/same_kernel/prof_raw_torch --audio-root $W/audio/torchprof-$JOB --concurrency 8 --min-requests 16 >> $LOGDIR/client.log 2>&1
  grep -E 'ok=' $LOGDIR/client.log | tail -n 1 >> $LOGDIR/events.log; }
client 0
curl -s -X POST http://127.0.0.1:$port/start_profile >> $LOGDIR/events.log 2>&1; echo >> $LOGDIR/events.log
client 1
curl -s -X POST http://127.0.0.1:$port/stop_profile >> $LOGDIR/events.log 2>&1; echo >> $LOGDIR/events.log
log "profile stopped, waiting for traces"
# wait until at least one trace per stage exists and the directory has stopped growing for 60 s
last=; still=0
for _ in $(seq 90); do sleep 10
  n=$(find $W/torchprof-vllm-omni -name '*trace*.json*' 2>/dev/null | wc -l); sz=$(du -sb $W/torchprof-vllm-omni | cut -f1)
  if [ $n -ge 3 ] && [ "$sz" = "$last" ]; then still=$((still+1)); [ $still -ge 6 ] && break; else still=0; fi; last=$sz
done
bash $OMNI/scripts/server.sh stop $name >> $LOGDIR/events.log 2>&1
find $W/torchprof-vllm-omni -type f | head -n 20 >> $LOGDIR/events.log
mkdir -p $OMNI/same_kernel/csv
python3 $OMNI/scripts/torch_trace_kernels.py --dir $W/torchprof-vllm-omni --out $OMNI/same_kernel/csv/vllm-omni_cuda_gpu_kern_sum.csv >> $LOGDIR/events.log 2>&1 \
  && python3 $OMNI/scripts/kernel_table.py $OMNI/same_kernel/csv/vllm-omni_cuda_gpu_kern_sum.csv vllm-omni vllm-omni_samekernel_2gpu_prof speech \
     | sed 's/traced from launch with Nsight Systems (`--cuda-graph-trace=node`, so kernels inside CUDA graphs count one by one)/traced with vLLM-Omni'"'"'s torch profiler (CUPTI lists the kernels inside CUDA graph replays)/; s/the 64-request captured pass after a discarded pass of 32/a 16-request captured pass after a discarded pass of 16/' \
     > $OMNI/same_kernel/vllm-omni_kernels.md && log "wrote same_kernel/vllm-omni_kernels.md"
log "done"
