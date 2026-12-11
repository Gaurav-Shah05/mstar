# SGLang-Omni default arm, 2 GPUs: docs/cookbook/qwen3_omni.md and docs/basic_usage/qwen3_omni.md,
# "the CLI without --text-only for the standard speech pipeline" (the cookbook's Thinker-Talker,
# Disaggregated, TP=1, BF16 row: 2 GPUs). The default placement puts the encoders, Thinker and
# Code2Wav on GPU 0 and the Talker on GPU 1.
ENGINE=sglang-omni; ENV=sglang-omni; ARM=default; LAYOUT="2 GPU"; LAYOUT_DIR=2gpu; GPUS=2
WORKLOADS="speech text"; HEALTH=/health; TIMEOUT=3600
CMD=(sgl-omni serve --model-path Qwen/Qwen3-Omni-30B-A3B-Instruct --port PORT)
# The first start JIT-builds FlashInfer's fused_moe_90 for the Talker, which took over 600 s on a shared
# node and tripped the startup watchdog ("Process talker_ar made no startup progress for 600s ... can
# raise SGLANG_OMNI_STARTUP_TIMEOUT"). The raise below is the fix that error names.
EXTRA_ENV="SGLANG_OMNI_STARTUP_TIMEOUT=3600"
