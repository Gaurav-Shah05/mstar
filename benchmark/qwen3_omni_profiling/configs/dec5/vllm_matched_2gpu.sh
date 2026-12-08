# vLLM matched arm, 2 GPUs, Thinker only: the default command with FlashInfer attention and at most
# 64 sequences.
ENGINE=vllm; ENV=vllm; ARM=matched; LAYOUT="2 GPU"; LAYOUT_DIR=2gpu; GPUS=2
WORKLOADS="text"; HEALTH=/health; TIMEOUT=3600
CMD=(vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --dtype bfloat16 --max-model-len 32768 --allowed-local-media-path / -tp 2 --attention-backend FLASHINFER --max-num-seqs 64 --port PORT)
