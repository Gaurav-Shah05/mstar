# vLLM default arm, 2 GPUs, Thinker only (text output). No vLLM recipe covers Qwen3-Omni; the
# model card's vLLM section gives `vllm serve ... --dtype bfloat16 --max-model-len 32768
# --allowed-local-media-path / -tp 1` for one GPU and -tp <n> for several. Two GPUs: -tp 2.
ENGINE=vllm; ENV=vllm; ARM=default; LAYOUT="2 GPU"; LAYOUT_DIR=2gpu; GPUS=2
WORKLOADS="text"; HEALTH=/health; TIMEOUT=3600
CMD=(vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --dtype bfloat16 --max-model-len 32768 --allowed-local-media-path / -tp 2 --port PORT)
