# vLLM-Omni matched arm, 2 GPUs: the default deploy config with FlashInfer attention on the Thinker
# and Talker (vLLM's default on H200 is FlashAttention), at most 64 sequences on the Thinker and 32
# on the Talker and Code2Wav (the default is 64 on each stage).
ENGINE=vllm-omni; ENV=vllm-omni; ARM=matched; LAYOUT="2 GPU"; LAYOUT_DIR=2gpu; GPUS=2
WORKLOADS="speech text"; HEALTH=/health; TIMEOUT=3600
CMD=(vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni --port PORT --stage-overrides '{"0": {"attention_backend": "FLASHINFER", "max_num_seqs": 64}, "1": {"attention_backend": "FLASHINFER", "max_num_seqs": 32}, "2": {"max_num_seqs": 32}}')
