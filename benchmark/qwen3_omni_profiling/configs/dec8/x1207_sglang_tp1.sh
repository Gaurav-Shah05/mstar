# Experiment 1: SGLang serving the Thinker on one GPU, the job's second GPU (where M*'s Thinker runs).
ENGINE=sglang; ENV=sglang; ARM=matched; LAYOUT="1 GPU"; LAYOUT_DIR=1gpu; GPUS=1
WORKLOADS="text"; HEALTH=/health; TIMEOUT=3600
CMD=(python -m sglang.launch_server --model-path Qwen/Qwen3-Omni-30B-A3B-Instruct --attention-backend flashinfer --max-running-requests 64 --port PORT)
PRE_START='export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES#*,}'
