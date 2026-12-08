# vLLM-Omni default arm, 2 GPUs: recipes/Qwen/Qwen3-Omni.md, "Start server (single command)".
# The registry default deploy config vllm_omni/deploy/qwen3_omni_moe.yaml puts the Thinker on
# GPU 0 and the Talker and Code2Wav on GPU 1 ("verified on 2x H100"); no flags beyond --omni.
ENGINE=vllm-omni; ENV=vllm-omni; ARM=default; LAYOUT="2 GPU"; LAYOUT_DIR=2gpu; GPUS=2
WORKLOADS="speech text"; HEALTH=/health; TIMEOUT=3600
CMD=(vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni --port PORT)
