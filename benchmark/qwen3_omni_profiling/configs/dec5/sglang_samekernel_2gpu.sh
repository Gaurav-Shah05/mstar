# SGLang, same-kernel arm, 2 GPUs, Thinker only. The matched arm's flags plus Triton fused MoE
# and FA3 for the vision encoder (its default, set here so the log shows it). SGLang captures
# decode only and does not torch.compile by default.
# SGLANG_FLASHINFER_USE_TENSOR_CORE=true: FlashInfer's tensor-core decode kernel, as on every engine here.
ENGINE=sglang; ENV=sglang; ARM=samekernel; LAYOUT="2 GPU"; LAYOUT_DIR=2gpu; GPUS=2
WORKLOADS="text"; HEALTH=/health; TIMEOUT=3600
CMD=(python -m sglang.launch_server --model-path Qwen/Qwen3-Omni-30B-A3B-Instruct --tp 2 --attention-backend flashinfer --max-running-requests 64 --moe-runner-backend triton --mm-attention-backend fa3 --port PORT)
EXTRA_ENV="TORCH_COMPILE_DISABLE=1 SGLANG_FLASHINFER_USE_TENSOR_CORE=true"
