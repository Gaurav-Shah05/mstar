# SGLang-Omni, same-kernel arm, 2 GPUs. The matched arm's flags plus Triton fused MoE in the
# Talker (its default there is FlashInfer's TRT-LLM MoE, which M* cannot run) and in the Thinker
# (already its default), and the audio encoder's layer CUDA graphs off. SGLang captures decode
# only and does not torch.compile by default. TORCH_COMPILE_DISABLE=1 as on every engine here.
# SGLANG_FLASHINFER_USE_TENSOR_CORE=true: FlashInfer's tensor-core decode kernel, as on every engine here.
ENGINE=sglang-omni; ENV=sglang-omni; ARM=samekernel; LAYOUT="2 GPU"; LAYOUT_DIR=2gpu; GPUS=2
WORKLOADS="speech text"; HEALTH=/health; TIMEOUT=3600
CMD=(sgl-omni serve --model-path Qwen/Qwen3-Omni-30B-A3B-Instruct --port PORT --thinker.engine.attention_backend flashinfer --talker_ar.engine.attention_backend flashinfer --thinker.engine.max_running_requests 64 --talker_ar.engine.max_running_requests 32 --thinker.engine.moe_runner_backend triton --talker_ar.engine.moe_runner_backend triton --audio_encoder.factory.enable_layer_cuda_graph false)
EXTRA_ENV="SGLANG_OMNI_STARTUP_TIMEOUT=3600 TORCH_COMPILE_DISABLE=1 SGLANG_FLASHINFER_USE_TENSOR_CORE=true"
