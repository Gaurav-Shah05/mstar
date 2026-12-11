# SGLang default arm, 1 GPU (extra layout), Thinker only: the plain launch on one GPU.
ENGINE=sglang; ENV=sglang; ARM=default; LAYOUT="1 GPU"; LAYOUT_DIR=1gpu; GPUS=1
WORKLOADS="text"; HEALTH=/health; TIMEOUT=3600
CMD=(python -m sglang.launch_server --model-path Qwen/Qwen3-Omni-30B-A3B-Instruct --tp 1 --port PORT)
