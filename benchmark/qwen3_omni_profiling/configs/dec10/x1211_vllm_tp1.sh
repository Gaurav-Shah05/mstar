# x1211, cap 128: vLLM serving the Thinker on one GPU, the job's second GPU (where M*'s Thinker runs).
ENGINE=vllm; ENV=vllm; ARM=cap128; LAYOUT="1 GPU"; LAYOUT_DIR=1gpu; GPUS=1
WORKLOADS="text"; HEALTH=/health; TIMEOUT=3600
CMD=(vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --dtype bfloat16 --max-model-len 32768 --allowed-local-media-path / --attention-backend FLASHINFER --max-num-seqs 128 --port PORT)
PRE_START='export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES#*,}'
