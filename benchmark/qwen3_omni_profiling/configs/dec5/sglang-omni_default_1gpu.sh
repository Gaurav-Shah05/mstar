# SGLang-Omni default arm, 1 GPU (extra layout): the cookbook's colocated row for H200,
# `--colocate --config examples/configs/qwen3_omni_colocated_h200.yaml` (copied here unchanged from
# the v0.2.0 tag, configs/sglang-omni/).
ENGINE=sglang-omni; ENV=sglang-omni; ARM=default; LAYOUT="1 GPU"; LAYOUT_DIR=1gpu; GPUS=1
WORKLOADS="speech text"; HEALTH=/health; TIMEOUT=3600
CMD=(sgl-omni serve --model-path Qwen/Qwen3-Omni-30B-A3B-Instruct --config $OMNI/configs/sglang-omni/qwen3_omni_colocated_h200.yaml --colocate --port PORT)
# The first start JIT-builds FlashInfer's fused_moe_90 for the Talker, which took over 600 s on a shared
# node and tripped the startup watchdog ("Process talker_ar made no startup progress for 600s ... can
# raise SGLANG_OMNI_STARTUP_TIMEOUT"). The raise below is the fix that error names.
EXTRA_ENV="SGLANG_OMNI_STARTUP_TIMEOUT=3600"
