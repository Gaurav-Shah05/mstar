# The cap64 config with M*'s per-phase host timing logged every 200 worker iterations. Not a measured point.
ENGINE=mstar; ENV=mstar; ARM=matched-cap64-phase; LAYOUT="Thinker on 1 GPU"; LAYOUT_DIR=1gpu; GPUS=1
WORKLOADS="text"; HEALTH=/health; TIMEOUT=7200
CMD=(mstar serve qwen3_omni --config $OMNI/configs/mstar/qwen3omni_2gpu_matched.yaml -O2 --port PORT)
EXTRA_ENV="MSTAR_SERVER_BIN=/workspace/root-bench/omni/envs/mstar/src/rust/server/target/release/mstar-server PYTHONPATH=/shared/bench-pareto-1204/omni-exp1207/mstar-cap64:/shared/bench-pareto-1204/omni/scripts MSTAR_PHASE_TIMING=200"
