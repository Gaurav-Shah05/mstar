# Experiment 1: vLLM-Omni's thinker-only pipeline on one GPU, the job's second GPU (where M*'s Thinker runs).
ENGINE=vllm-omni; ENV=vllm-omni; ARM=matched-thinker-only; LAYOUT="1 GPU"; LAYOUT_DIR=1gpu; GPUS=1
WORKLOADS="text"; HEALTH=/health; TIMEOUT=3600
CMD=(vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni --deploy-config $OMNI/configs/vllm-omni/qwen3_omni_moe_thinker_only_tp1_x1207.yaml --port PORT)
PRE_START='export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES#*,}'
