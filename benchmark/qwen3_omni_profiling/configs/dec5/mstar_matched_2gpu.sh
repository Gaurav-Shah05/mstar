# M* matched arm, 2 GPUs. The default config plus one cap shared by every engine in this arm:
# at most 64 requests in flight (max_concurrent_requests). Attention is already FlashInfer
# (paged for the Thinker and Talker, ragged for the encoders), CUDA graphs are on and the weights
# bf16. M*'s Talker batches at most 32 requests (TalkerSubmodule.MAX_BATCH_SIZE), a constant the
# other engines' Talkers are capped to in this arm.
ENGINE=mstar; ENV=mstar; ARM=matched; LAYOUT="2 GPU"; LAYOUT_DIR=2gpu; GPUS=2
WORKLOADS="speech text"; HEALTH=/health; TIMEOUT=7200
CMD=(mstar serve qwen3_omni --config $OMNI/configs/mstar/qwen3omni_2gpu_matched.yaml -O2 --port PORT)
