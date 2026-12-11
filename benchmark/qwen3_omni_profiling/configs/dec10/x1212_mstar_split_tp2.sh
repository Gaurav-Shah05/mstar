# x1211: M* on dba434f05 with #1659, #1660, #1682, #1688 and #1690, and the Thinker's mixed steps split into decode and prefill kernels, the Thinker at TP2 on two GPUs (qwen3omni_thinker_tp2_2gpu.yaml), cap 128.
ENGINE=mstar; ENV=mstar; ARM=cap128-1690split; LAYOUT="2 GPU, Thinker TP2"; LAYOUT_DIR=2gpu-tp2; GPUS=2
WORKLOADS="text"; HEALTH=/health; TIMEOUT=7200
CMD=(mstar serve qwen3_omni --config $OMNI/configs/mstar/${X1211_TP2_YAML:-qwen3omni_x1211_tp2_2gpu.yaml} -O2 --port PORT)
EXTRA_ENV="MSTAR_SERVER_BIN=/workspace/root-bench/omni/envs/mstar/src/rust/server/target/release/mstar-server PYTHONPATH=/shared/bench-pareto-1204/omni-exp1207/mstar-x1212-split:/shared/bench-pareto-1204/omni/scripts"
