# vLLM default arm, 1 GPU (extra layout), Thinker only: the model card's single-GPU command.
ENGINE=vllm; ENV=vllm; ARM=default; LAYOUT="1 GPU"; LAYOUT_DIR=1gpu; GPUS=1
WORKLOADS="text"; HEALTH=/health; TIMEOUT=3600
CMD=(vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --dtype bfloat16 --max-model-len 32768 --allowed-local-media-path / -tp 1 --port PORT)
