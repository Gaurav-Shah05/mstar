# Experiment 2: SGLang with the Thinker at TP2, the matched arm's command.
ENGINE=sglang; ENV=sglang; ARM=matched; LAYOUT="2 GPU, Thinker TP2"; LAYOUT_DIR=2gpu-tp2; GPUS=2
WORKLOADS="text"; HEALTH=/health; TIMEOUT=3600
CMD=(python -m sglang.launch_server --model-path Qwen/Qwen3-Omni-30B-A3B-Instruct --tp 2 --attention-backend flashinfer --max-running-requests 64 --port PORT)
