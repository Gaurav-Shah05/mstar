# Exp 4: same-kernel settings with #1659 and #1660: the same-kernel tree (dba434f05 plus the
# same-kernel commits, so CUDA graphs only for decode) with the three commits applied. Compile off,
# grouped Triton fused MoE at every batch size, FA3 encoders, FlashInfer tensor-core decode.
# The 2-GPU layout with the Thinker on rank 1; only the Thinker's GPU is counted.
ENGINE=mstar; ENV=mstar-sk; ARM=samekernel-1659-1660; LAYOUT="Thinker on 1 GPU"; LAYOUT_DIR=1gpu; GPUS=1
WORKLOADS="text"; HEALTH=/health; TIMEOUT=7200
CMD=(mstar serve qwen3_omni --config $OMNI/configs/mstar/qwen3omni_2gpu_samekernel.yaml -O0 --port PORT)
EXTRA_ENV="TORCH_COMPILE_DISABLE=1 MSTAR_KERNEL_TABLES=$OMNI/same_kernel/mstar_tables MSTAR_SERVER_BIN=$W/envs/mstar-sk/src/rust/server/target/release/mstar-server PYTHONPATH=/shared/bench-pareto-1204/omni-exp1207/mstar-1659-1660-sk:/shared/bench-pareto-1204/omni/scripts"
