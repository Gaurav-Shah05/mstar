# SGLang default arm, 2 GPUs, Thinker only (text output). SGLang lists Qwen3-Omni among its
# multimodal models (Thinker only, docs/supported-models/multimodal_language_models) and has no
# cookbook page for it, so this is the plain launch with tensor parallelism over the two GPUs.
ENGINE=sglang; ENV=sglang; ARM=default; LAYOUT="2 GPU"; LAYOUT_DIR=2gpu; GPUS=2
WORKLOADS="text"; HEALTH=/health; TIMEOUT=3600
CMD=(python -m sglang.launch_server --model-path Qwen/Qwen3-Omni-30B-A3B-Instruct --tp 2 --port PORT)
