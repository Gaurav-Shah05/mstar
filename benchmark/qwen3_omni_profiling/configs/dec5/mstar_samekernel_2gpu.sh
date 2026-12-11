# M*, same-kernel arm, 2 GPUs (SAME_KERNEL_BRIEF.md). envs/mstar-sk is dba434f05 plus
# same_kernel/mstar.diff (CUDA graphs only for the Thinker and Talker decode walks and the
# Code2Wav chunk) and fa3-fwd.
# torch.compile off (TORCH_COMPILE_DISABLE=1, so -O does nothing). Both MoE layers on the grouped
# Triton fused-MoE kernel at every batch size (MSTAR_KERNEL_TABLES adds a grouped-only moe_decode
# entry for the Talker's experts). Encoder attention on FA3 (backend: dense in the YAML). The
# matched arm's cap of 64. PYTHONPATH points the server at the same-kernel tree, not the main one.
ENGINE=mstar; ENV=mstar-sk; ARM=samekernel; LAYOUT="2 GPU"; LAYOUT_DIR=2gpu; GPUS=2
WORKLOADS="speech text"; HEALTH=/health; TIMEOUT=7200
CMD=(mstar serve qwen3_omni --config $OMNI/configs/mstar/qwen3omni_2gpu_samekernel.yaml -O0 --port PORT)
EXTRA_ENV="TORCH_COMPILE_DISABLE=1 MSTAR_KERNEL_TABLES=$OMNI/same_kernel/mstar_tables PYTHONPATH=$W/envs/mstar-sk/src"
