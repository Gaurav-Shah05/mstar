# Kernel check only, not a measured config: vllm-omni_samekernel_2gpu.sh with a torch profiler on
# every stage (profiler_config), which registers /start_profile and /stop_profile. Nsight Systems
# with node-level graph tracing crashed vLLM-Omni's Talker (unspecified launch failure), as in the
# TTS category. The frontend (CPU-only) profiler and stack capture are off: only GPU kernels are
# read from these traces.
# vLLM-Omni, same-kernel arm, 2 GPUs. FlashInfer attention with use_trtllm_attention false (so
# decode runs FlashInfer's tensor-core kernel, not XQA), and the matched arm's caps (FlashInfer in the
# Thinker and Talker, max_num_seqs 64 / 32 / 32) plus compilation mode 0 (no torch.compile) with
# full CUDA graphs for decode only in the Thinker and Talker, and full graphs for Code2Wav, which
# every omni engine captures (vLLM-Omni's default captures it through torch.compile; mode 0 has no
# compile, so it is captured whole). MoE stays on
# vLLM's Triton fused MoE, its default. TORCH_COMPILE_DISABLE=1 as on every engine in this arm.
ENGINE=vllm-omni; ENV=vllm-omni; ARM=samekernel; LAYOUT="2 GPU"; LAYOUT_DIR=2gpu; GPUS=2
WORKLOADS="speech text"; HEALTH=/health; TIMEOUT=3600
CMD=(vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni --port PORT --stage-overrides '{"0": {"attention_config": {"backend": "FLASHINFER", "use_trtllm_attention": false}, "max_num_seqs": 64, "compilation_config": {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}, "profiler_config": {"profiler": "torch", "torch_profiler_dir": "/workspace/root-bench/omni/torchprof-vllm-omni", "ignore_frontend": true, "torch_profiler_with_stack": false}}, "1": {"attention_config": {"backend": "FLASHINFER", "use_trtllm_attention": false}, "max_num_seqs": 32, "compilation_config": {"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}, "profiler_config": {"profiler": "torch", "torch_profiler_dir": "/workspace/root-bench/omni/torchprof-vllm-omni", "ignore_frontend": true, "torch_profiler_with_stack": false}}, "2": {"max_num_seqs": 32, "compilation_config": {"mode": 0, "cudagraph_mode": "FULL"}, "profiler_config": {"profiler": "torch", "torch_profiler_dir": "/workspace/root-bench/omni/torchprof-vllm-omni", "ignore_frontend": true, "torch_profiler_with_stack": false}}}')
EXTRA_ENV="TORCH_COMPILE_DISABLE=1"
