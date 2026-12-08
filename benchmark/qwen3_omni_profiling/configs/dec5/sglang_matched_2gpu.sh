# SGLang matched arm, 2 GPUs, Thinker only: the default command with FlashInfer attention and at
# most 64 running requests.
ENGINE=sglang; ENV=sglang; ARM=matched; LAYOUT="2 GPU"; LAYOUT_DIR=2gpu; GPUS=2
WORKLOADS="text"; HEALTH=/health; TIMEOUT=3600
CMD=(python -m sglang.launch_server --model-path Qwen/Qwen3-Omni-30B-A3B-Instruct --tp 2 --attention-backend flashinfer --max-running-requests 64 --port PORT)
