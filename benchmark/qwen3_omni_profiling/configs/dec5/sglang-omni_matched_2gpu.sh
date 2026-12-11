# SGLang-Omni matched arm, 2 GPUs: the default speech pipeline with FlashInfer attention on the
# Thinker and Talker engines (SGLang's default on H200 is FA3), at most 64 running requests on the
# Thinker and 32 on the Talker.
ENGINE=sglang-omni; ENV=sglang-omni; ARM=matched; LAYOUT="2 GPU"; LAYOUT_DIR=2gpu; GPUS=2
WORKLOADS="speech text"; HEALTH=/health; TIMEOUT=3600
CMD=(sgl-omni serve --model-path Qwen/Qwen3-Omni-30B-A3B-Instruct --port PORT --thinker.engine.attention_backend flashinfer --talker_ar.engine.attention_backend flashinfer --thinker.engine.max_running_requests 64 --talker_ar.engine.max_running_requests 32)
# The first start JIT-builds FlashInfer's fused_moe_90 for the Talker, which took over 600 s on a shared
# node and tripped the startup watchdog ("Process talker_ar made no startup progress for 600s ... can
# raise SGLANG_OMNI_STARTUP_TIMEOUT"). The raise below is the fix that error names.
EXTRA_ENV="SGLANG_OMNI_STARTUP_TIMEOUT=3600"
