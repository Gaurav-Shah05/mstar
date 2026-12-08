# vLLM, same-kernel arm, 2 GPUs, Thinker only. FlashInfer with use_trtllm_attention false (tensor-core
# decode, not XQA), the matched arm's cap, -O0 with full CUDA
# graphs for decode only, Triton fused MoE and FLASH_ATTN for the vision encoder (both its
# defaults, set here so the log shows them).
ENGINE=vllm; ENV=vllm; ARM=samekernel; LAYOUT="2 GPU"; LAYOUT_DIR=2gpu; GPUS=2
WORKLOADS="text"; HEALTH=/health; TIMEOUT=3600
CMD=(vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --dtype bfloat16 --max-model-len 32768 --allowed-local-media-path / -tp 2 --attention-config '{"backend": "FLASHINFER", "use_trtllm_attention": false}' --max-num-seqs 64 -O0 --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' --moe-backend triton --mm-encoder-attn-backend FLASH_ATTN --port PORT)
EXTRA_ENV="TORCH_COMPILE_DISABLE=1"
