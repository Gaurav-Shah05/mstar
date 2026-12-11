# x1211: M* on dba434f05 with #1659, #1660, #1682, #1688 and #1690, the 2-GPU layout with the Thinker on one GPU, cap 128.
ENGINE=mstar; ENV=mstar; ARM=cap128-1690; LAYOUT="Thinker on 1 GPU"; LAYOUT_DIR=1gpu; GPUS=1
WORKLOADS="text"; HEALTH=/health; TIMEOUT=7200
CMD=(mstar serve qwen3_omni --config $OMNI/configs/mstar/qwen3omni_x1211_2gpu.yaml -O2 --port PORT)
EXTRA_ENV="MSTAR_SERVER_BIN=/workspace/root-bench/omni/envs/mstar/src/rust/server/target/release/mstar-server CUDA_LAUNCH_BLOCKING=1 PYTHONPATH=/shared/bench-pareto-1204/omni-exp1207/mstar-x1211-1690:/shared/bench-pareto-1204/omni/scripts"
