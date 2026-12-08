# Experiment 2: vLLM-Omni's thinker-only pipeline at TP2 on both GPUs.
ENGINE=vllm-omni; ENV=vllm-omni; ARM=matched-thinker-only; LAYOUT="2 GPU, Thinker TP2"; LAYOUT_DIR=2gpu-tp2; GPUS=2
WORKLOADS="text"; HEALTH=/health; TIMEOUT=3600
CMD=(vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni --deploy-config $OMNI/configs/vllm-omni/qwen3_omni_moe_thinker_only_tp2_x1207.yaml --port PORT)
