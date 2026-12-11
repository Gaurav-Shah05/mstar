# vLLM-Omni default arm, 1 GPU (extra layout): the opt-in single-H200 profile
# qwen3_omni_moe_mrv2_h200.yaml (docs/design/qwen3_omni_mrv2_performance.md), under MPS as its header
# asks, through the overlay configs/vllm-omni/qwen3_omni_moe_mrv2_h200_mps.yaml.
ENGINE=vllm-omni; ENV=vllm-omni; ARM=default; LAYOUT="1 GPU"; LAYOUT_DIR=1gpu; GPUS=1
WORKLOADS="speech text"; HEALTH=/health; TIMEOUT=3600
CMD=(vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni --port PORT --deploy-config $OMNI/configs/vllm-omni/qwen3_omni_moe_mrv2_h200_mps.yaml)
