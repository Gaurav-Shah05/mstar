# Experiment 2: M* with the Thinker at TP2 on both GPUs, encoders, Talker and Code2Wav on rank 0, decode graphs up to 64.
ENGINE=mstar; ENV=mstar; ARM=matched-cap64; LAYOUT="2 GPU, Thinker TP2"; LAYOUT_DIR=2gpu-tp2; GPUS=2
WORKLOADS="text"; HEALTH=/health; TIMEOUT=7200
CMD=(mstar serve qwen3_omni --config $OMNI/configs/mstar/qwen3omni_x1207_tp2_2gpu.yaml -O2 --port PORT)
EXTRA_ENV="MSTAR_SERVER_BIN=/workspace/root-bench/omni/envs/mstar/src/rust/server/target/release/mstar-server PYTHONPATH=/shared/bench-pareto-1204/omni-exp1207/mstar-cap64:/shared/bench-pareto-1204/omni/scripts"
