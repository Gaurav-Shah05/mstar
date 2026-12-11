# x1211, cap 128: vLLM with the Thinker at TP2, the matched arm's command.
ENGINE=vllm; ENV=vllm; ARM=cap128; LAYOUT="2 GPU, Thinker TP2"; LAYOUT_DIR=2gpu-tp2; GPUS=2
WORKLOADS="text"; HEALTH=/health; TIMEOUT=3600
CMD=(vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --dtype bfloat16 --max-model-len 32768 --allowed-local-media-path / -tp 2 --attention-backend FLASHINFER --max-num-seqs 128 --port PORT)
