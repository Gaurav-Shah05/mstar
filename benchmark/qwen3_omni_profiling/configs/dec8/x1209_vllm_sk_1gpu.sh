# Exp 4: vLLM with same-kernel settings, the Thinker on one GPU (the job's second GPU, where M*'s Thinker runs).
# The same-kernel command from the first runs without -tp 2: FlashInfer tensor-core decode (use_trtllm_attention
# false), -O0 with full CUDA graphs for decode only, Triton fused MoE, FLASH_ATTN for the vision encoder.
ENGINE=vllm; ENV=vllm; ARM=samekernel; LAYOUT="1 GPU"; LAYOUT_DIR=1gpu; GPUS=1
WORKLOADS="text"; HEALTH=/health; TIMEOUT=3600
CMD=(vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --dtype bfloat16 --max-model-len 32768 --allowed-local-media-path / --attention-config '{"backend": "FLASHINFER", "use_trtllm_attention": false}' --max-num-seqs 64 -O0 --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' --moe-backend triton --mm-encoder-attn-backend FLASH_ATTN --port PORT)
EXTRA_ENV="TORCH_COMPILE_DISABLE=1"
PRE_START='export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES#*,}'
