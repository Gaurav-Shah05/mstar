# Qwen3-Omni serving benchmark: methodology

This page says what was measured, how, and where each engine's setup comes from, so that a
reader who doubts a number can check it or rerun it. Results are in `results.json`, one line per
request in `raw/`, and every server command in `configs/` and `logs/`.

## What is compared

| Engine | Version | Install |
| --- | --- | --- |
| M\* | git `dba434f050f8503cc1d096d83961631ff5825930` (main on Dec 4, 2026) | `envs/mstar/INSTALL.md` |
| vLLM-Omni | 0.34.0 (PyPI, Nov 22, 2026) on vLLM 0.34.0 | `envs/vllm-omni/INSTALL.md` |
| SGLang-Omni | 0.2.0 (PyPI, Oct 27, 2026), which pins SGLang 0.5.22 | `envs/sglang-omni/INSTALL.md` |
| vLLM | 0.34.0 (PyPI, Nov 16, 2026), Thinker only | `envs/vllm/INSTALL.md` |
| SGLang | 1.0.0 (PyPI, Dec 1, 2026), Thinker only | `envs/sglang/INSTALL.md` |

Each version is the latest stable release on PyPI on Dec 4, 2026 (checked against the projects'
GitHub tags). The model is `Qwen/Qwen3-Omni-30B-A3B-Instruct` at revision
`26291f793822fb6be9555850f06dfe95f2d7e695`, bf16 weights, read from a local NVMe copy.

Plain vLLM and SGLang serve only the Thinker (text output), as their docs state, so they appear in
the text-only workload and not in the spoken-reply workload.

## Hardware

One node of the `mstar-slurm` cluster with 8x H200 141 GB (driver 580.178.04, which reports CUDA
13.0), two GPUs per deployment in the main comparison and one in the extra 1-GPU layout. Every job records `nvidia-smi -q`, the node, the GPU indices Slurm
gave it and the other jobs on the node in `logs/job-<id>/hw/`. The cluster is shared with other
users, who ran jobs on the other GPUs of the same node during these measurements. GPUs are handed
out by Slurm through `CUDA_VISIBLE_DEVICES` and are not fenced, and GPU clocks are unlocked and
cannot be locked on these nodes, so clock boost, other tenants' power draw and host CPU load can
move a number by a few percent between runs. The three repeats are there to show that spread.

## Workloads

Both workloads use the same kind of request: one Food-101 image (validation split, at most 512 px
on a side) and a short question about it, with the system prompt that Qwen's own examples use for
spoken replies ("You are Qwen, a virtual human developed by the Qwen Team..."). The images and
questions are those of the repo's `benchmark.dataset.Food101Dataset` (the split shuffled with seed
42, questions cycled from its five prompts), extended from its 100 images to 3,200 so that no
request in one server's lifetime repeats an image. `scripts/make_dataset.py` builds the set.
Every request carries the image as a base64 data URL in an OpenAI `image_url` content part, the
same bytes for every engine.

1. **Spoken reply.** Text and streamed audio out (`modalities: ["text", "audio"]`). The Thinker
   decodes greedily (`temperature: 0`) up to `max_tokens: 256` and stops at its own end token,
   which the Talker needs: forcing the Thinker past its end (`ignore_eos`) is undefined for the
   Talker. The Talker samples at each engine's default, which is the checkpoint's
   `generation_config.json` for all three (temperature 0.9, top-k 50, repetition penalty 1.05).
   Because the Thinker is greedy and the inputs are identical, the three engines speak nearly the
   same answers, and the output lengths are recorded per request to check that.
2. **Text-only Thinker.** Text out (`modalities: ["text"]` for the omni engines, nothing for plain
   vLLM and SGLang). Greedy, exactly 256 output tokens per request (`max_tokens: 256` with
   `ignore_eos: true`). The omni engines serve this from the same 2-GPU deployment as the spoken
   reply, so their Talker GPU idles. This workload draws on images 1,600 to 3,199, so it never
   meets an image the spoken-reply sweep on the same server already cached.

## Client and sweep

The client is the repo's harness: `benchmark.runner`'s closed-loop driver
(`Benchmark._run_concurrent_closed_loop`), `benchmark.request`'s request records, SSE parsing and
OpenAI message builder, and `benchmark.base.Qwen3Omni` for the system prompt and tokenizer. The
additions this campaign needed are in `scripts/omni_bench.py`:

- one OpenAI chat adapter that sends the same request body to all five engines. Only two fields
  differ, both forced by the servers' APIs: the name each server uses for raw 16-bit PCM audio in a
  stream (`pcm16` for M\* and vLLM-Omni, `pcm` for SGLang-Omni), and the `modalities` field, which
  plain vLLM and SGLang do not take.
- audio decoded to samples whatever container a chunk arrives in (raw PCM or a WAV chunk), with
  the sample rate checked (24 kHz for all three), so audio seconds come from samples.
- a warmup of `concurrency` requests on images the measured requests do not use, and a fresh slice
  of images for each concurrency point. A measured request therefore never hits a prefix cache or
  an image cache filled by an earlier request of the same server. The system prompt is the same
  for every request, and every engine may cache it.
- one JSONL line per request with its timings, token and audio counts, text, and errors.

Each engine runs one closed-loop sweep per server start: concurrency 1, 2, 4, 8, 16, 32, 64 and
128, with `max(64, 4 x concurrency)` measured requests per point after the warmup. A sweep stops
early when more than 10% of a point's requests fail, and that is recorded. Each of the three
repeats is a round that starts every server afresh and runs all engines back to back on the same
node and GPUs, with their order rotated: round 1 runs M\*, vLLM-Omni, SGLang-Omni, vLLM and SGLang,
round 2 starts at vLLM-Omni and round 3 at SGLang-Omni. The rounds run one after another inside one
allocation (`scripts/driver.sh` reads them from `control/queue`, one engine per line, in round
order), because the shared cluster seldom frees two GPUs at once and a fresh job per round would
have waited hours each time. On Dec 4 the two GPUs came as two 1-GPU Slurm jobs on the same node
(9538 and 9584, `scripts/pair_driver.sh` and `scripts/pair_holder2.sh`), and the driver ran inside
the first with both GPUs visible. Every point records the physical GPUs it ran on. From 4:31 to
5:26 PM ET on Dec 4 the partner job was not running: its holding loop read one failed `squeue`
call ("Unable to contact slurm controller") as the end of the first job and exited, and the
driver kept using GPU 1 without holding it. When this was found at 5:24 PM no other job held
GPU 1, and a new partner job (9791) took it at 5:25:54 PM. The rounds in that window (vLLM-Omni
matched round 1 from c=16 on, SGLang-Omni and vLLM matched round 1) stay in the results.
Afterwards every 2-GPU round waits for a running partner job before it starts
(`scripts/wait_pair.sh`). A line whose job
ends before it finishes is put back at the front of the queue by the next driver and rerun in
full. Servers are started
and stopped by the repo's `server.sh` (`.claude/skills/benchmarking/scripts/server.sh`), which
checks the port, waits for `/health`, and reaps every process on stop. The client runs on the same node.

## Metrics

All times are measured at the client from the moment the request is sent.

- TTFT: time to the first text delta. TTFA: time to the first audio delta that holds samples.
- Spoken-reply throughput: seconds of audio received per wall second, over the measured requests
  of a point, divided by every GPU the deployment holds (2). Interactivity: 1 / median TTFA.
- Text throughput: output tokens per wall second divided by 2. Output tokens are the server's
  `usage.completion_tokens`. Interactivity: 1 / median time per output token, where a request's
  time per output token is (end-to-end time - TTFT) / (tokens - 1).
- Real-time factor per stream: end-to-end time / audio seconds. Streaming viability: the share of
  audio chunks that arrived before the previous chunk finished playing (the repo's definition).
- Wall time runs from the first measured request's send to the last one's end, so it includes the
  drain at the end of a closed-loop run.

In `results.json` throughput is the mean of the three repeats (each repeat's value is listed), and
interactivity and the p50 and p90 figures pool the successful requests of all repeats.

## Output checks

- Spoken reply: every successful request must return audio. Its audio is transcribed by Whisper
  large-v3-turbo (the repo's `benchmark.tts_wer.transcribe`) and scored against the same answer's
  own text after Whisper's English normalizer, as `benchmark/answer_audio_wer.py` does. A point
  passes when the median WER is at most 0.2 and at most 10% of answers are above 0.5, the repo's
  threshold for a garbled answer. The thresholds were set before any engine ran.
- Text-only: every successful request must return non-empty text and exactly 256 tokens. The
  one exception is SGLang-Omni: its OpenAI route and its Qwen3-Omni Thinker request builder take no
  `ignore_eos` (the builder constructs SGLang's `SamplingParams` from max_new_tokens, temperature,
  top-p, top-k, min-p, repetition penalty, stop and seed only), so its requests end at the model's
  own end token or at 256. For it a request passes when it ends with `finish_reason: stop` before
  256 tokens, and the share that reached 256 and the mean output length are reported with the
  point. Throughput counts the tokens each engine actually produced.

A point that fails its check is marked `failed` in `results.json` and is not a frontier point.

## Arms

### Default

Each engine as its own docs recommend for this model on these GPUs. Commands are in
`configs/<engine>_default_2gpu.sh`.

- M\*: `mstar serve qwen3_omni --config configs/mstar/qwen3omni_2gpu.yaml -O2` (the model's default
  config: Thinker and encoders on one GPU, Talker and Code2Wav on the other). `-O2` is what
  `docs/serving.rst` says to use "for numbers quoted against other engines".
- vLLM-Omni: `vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni`, per `recipes/Qwen/Qwen3-Omni.md`.
  It loads the registry default `vllm_omni/deploy/qwen3_omni_moe.yaml`: Thinker on GPU 0, Talker and
  Code2Wav on GPU 1, Thinker prefix cache on, `max_num_seqs` 64 per stage.
- SGLang-Omni: `sgl-omni serve --model-path Qwen/Qwen3-Omni-30B-A3B-Instruct`, the speech pipeline
  of `docs/basic_usage/qwen3_omni.md` and the cookbook's default row (Thinker-Talker, disaggregated,
  TP 1, BF16, 2 GPUs): encoders, Thinker and Code2Wav on GPU 0, Talker on GPU 1.
- vLLM: `vllm serve ... --dtype bfloat16 --max-model-len 32768 --allowed-local-media-path / -tp 2`,
  the model card's vLLM command with `-tp` set to the two GPUs. No vLLM recipe covers this model.
- SGLang: `python -m sglang.launch_server --model-path ... --tp 2`. SGLang lists the model (Thinker
  only) in its supported multimodal models and has no cookbook page for it.

### Matched

The same kernels and caps wherever an engine allows it. Commands are in
`configs/<engine>_matched_2gpu.sh`.

- Attention: FlashInfer for the Thinker and Talker on every engine (`attention_backend: FLASHINFER`
  per stage for vLLM-Omni, `--attention-backend FLASHINFER` for vLLM,
  `--thinker.engine.attention_backend flashinfer` and the same for `talker_ar` on SGLang-Omni,
  `--attention-backend flashinfer` for SGLang). M\* already attends through FlashInfer. The
  encoders keep each engine's own attention kernel: M\*'s run FlashInfer ragged attention, the
  others run their default ViT and audio-encoder kernels, which none of them exposes as one
  switch shared with the language model.
- CUDA graphs on (every engine's default), bf16 weights and activations (the checkpoint dtype).
- Caps: at most 64 requests running in the Thinker and 32 in the Talker. 32 is M\*'s fixed Talker
  batch limit (`TalkerSubmodule.MAX_BATCH_SIZE`), so the others' Talkers are capped to it
  (`max_num_seqs: 32` on vLLM-Omni stages 1 and 2, `--talker_ar.engine.max_running_requests 32`).
  M\* gets `max_concurrent_requests: 64`, the others `max_num_seqs: 64` or
  `max_running_requests 64` on the Thinker. At concurrency 128 every engine therefore queues.
  M\*'s Thinker takes at most 32 requests per decode step in both arms: it captures decode graphs
  for batch sizes up to 32 (`mstar/model/qwen3_omni/submodules.py`), and the engine caps a step at
  the largest captured batch (`Engine.get_max_batch_size`). So its cap of 64 does not bind, and
  from concurrency 32 on its extra requests wait for their first token. The list is fixed in the
  model's code (`get_accelerator_graph_configs`), with no config field for it, and it is measured
  as shipped.
- Decode kernels are not fully matched by "FlashInfer": vLLM-Omni's matched server log shows
  FlashInfer's XQA decode kernel (`decode_backend=xqa`), while M\* and SGLang-Omni decode on
  FlashInfer's other decode kernels. The same-kernel arm below sets one decode kernel on all
  engines.
- MoE kernels are not matched: vLLM-Omni runs vLLM's Triton fused MoE (its deploy config sets
  `moe_backend: triton`), SGLang-Omni's Talker uses FlashInfer CUTLASS MoE, and M\* runs its own
  fused MoE kernel. None of the engines can run another's MoE kernel.

### Same-kernel (added Dec 4, 5:30 PM ET)

Asked for after the matched arm: does M\*'s lead hold when every engine runs the same kernels?
The arm follows `/shared/bench-pareto-1204/SAME_KERNEL_BRIEF.md`. For each compute site one kernel
that every engine can run is set on all of them. Where a competitor cannot run M\*'s kernel, M\*
moves to the competitor's. No competitor is patched. Commands are in
`configs/<engine>_samekernel_2gpu.sh`. The sweep is c = 1, 8, 32, 64 and 128, three repeats with the
engine order rotated, with the matched arm's caps, inputs, sampling and output checks.

| Site | Setting on every engine | M\* change | Others |
| --- | --- | --- | --- |
| torch.compile | off | `TORCH_COMPILE_DISABLE=1` | the same, plus vLLM's compilation mode 0 (`-O0` for plain vLLM) |
| CUDA graphs | Thinker and Talker decode, and Code2Wav, which every omni engine captures. Prefill and the encoders eager. | `same_kernel/mstar.diff` drops the other captures | vLLM: `FULL_DECODE_ONLY` (Code2Wav stage `FULL`). SGLang family: decode only by default, SGLang-Omni's audio-encoder layer graphs off, its Code2Wav graph left on. |
| Thinker and Talker decode attention | FlashInfer tensor-core decode | `decode_tensor_cores: true` (its default) | vLLM: `use_trtllm_attention: false` (else XQA). SGLang family: `SGLANG_FLASHINFER_USE_TENSOR_CORE=true`. |
| MoE (Thinker and Talker) | Triton fused MoE (`fused_moe_kernel`, the vLLM-lineage grouped GEMM) | the Talker's experts take the grouped kernel at every batch size (`MSTAR_KERNEL_TABLES`), the Thinker's already did | vLLM family: its default. SGLang: `--moe-runner-backend triton`. SGLang-Omni: `moe_runner_backend triton` on the Talker (its default there is FlashInfer's TRT-LLM MoE, which M\* has no route to). |
| Vision and audio encoder attention | FlashAttention-3 | `backend: dense` (the fa3-fwd wheel) in place of FlashInfer's ragged prefill | vLLM family: `FLASH_ATTN`. SGLang: `--mm-attention-backend fa3`. |

M\* runs from `envs/mstar-sk`: the `same-kernel` branch of `/shared/bench-pareto-1204/mstar-samekernel`
at 013b25224, which is dba434f05 plus two Qwen3-Omni commits (lines added to
`mstar/model/qwen3_omni/submodules.py` only, `same_kernel/mstar.diff`) and the other categories'
commits to their own model files, with `fa3-fwd==0.0.2` installed. The server logs confirm the settings: M\* captures only `thinker_decode`,
`thinker_text_decode`, `talker_decode` and `code2wav_chunk`, reads grouped-only `moe_decode`
entries for both expert shapes and builds its encoder attention as `RaggedAttnBackend.DENSE`.
vLLM-Omni runs compilation mode NONE in all three stages, `FULL_DECODE_ONLY` graphs in the
Thinker and Talker, `FULL` graphs in Code2Wav, and FlashInfer with `decode_backend=flashinfer`.

Still different after this, by construction:

- Tile sizes of the shared Triton MoE kernel: each engine reads its own tuned table (M\*'s
  `moe_gemm` table, vLLM's H200 configs), and SGLang falls back to its defaults for these shapes.
- The kernels torch.compile would otherwise have fused (norms, activations, rotary embedding) are
  each engine's own eager kernels.
- Code2Wav is each engine's own implementation of the same network, and cuDNN picks different
  convolution kernels for them (see the kernel check).
- The Talker's code predictor: hand-written kernels in M\* and SGLang-Omni, plain PyTorch in
  vLLM-Omni that is fast only under torch.compile, which this arm turns off (see the kernel check).
- Prefill attention: each engine's FlashInfer prefill path, which the kernel check reports.

The kernel check (`scripts/profile_round.sh`) traces each server from launch with Nsight
Systems and writes the top 15 GPU kernels of a 64-request pass at c=8, after a discarded pass of
32, to `same_kernel/<engine>_kernels.md`. vLLM-Omni crashed under Nsight, so its check uses its own
torch profiler instead (`scripts/profile_torch_vllm_omni.sh`): a `profiler_config` on each stage,
`/start_profile` and `/stop_profile` around a 32-request pass at c=8 after a discarded pass of 32,
and `scripts/torch_trace_kernels.py` to sum the kernel events of the three stages' traces. Both
passes start at the first row of the dataset, so the captured pass repeats some of the discarded
pass's requests (for vLLM-Omni all of them), and an engine that caches prefixes or encoder outputs
skips that prefill and encoder work. The check shows which kernels run. Its prefill and encoder
shares are lower than in the sweep.

Kernel check (Dec 5, 1:59 to 2:22 AM ET for M\*, SGLang-Omni, vLLM and SGLang, 2:56 to 3:46 AM
for vLLM-Omni). The shared kernels run in all five engines: `fused_moe_kernel` for the Thinker's
and Talker's experts (the top kernel in four of them at 21 to 40% of GPU time, second in vLLM-Omni
at 9.1%), and FlashInfer's `BatchPrefillWithPagedKVCacheKernel` with
`PersistentVariableLengthMergeStates`, the tensor-core path, for Thinker and Talker attention.
Encoder attention runs `flash::FlashAttnFwdSm90` (FA3) in M\*, SGLang-Omni, vLLM and SGLang.
vLLM-Omni's encoder did not run in its captured pass, since that pass repeated the discarded pass's
images and they came from its cache. Its log selects `FLASH_ATTN` for the ViT, the setting under
which plain vLLM ran FA3. Unmatched, with the reason:

- MoE helpers (routing, token alignment, SwiGLU, top-k sum): each engine's own CUDA or Triton
  kernels around the shared grouped GEMM. None of the engines exposes them as a choice.
- Norms, rotary embedding and copies: each engine's own eager kernels, since torch.compile is off.
- The Talker's code predictor: M\* runs its own Triton kernels (`_cp_linear_kernel` and
  `_cp_attend_kernel`, 20% and 3% of its GPU time), SGLang-Omni a different set (its
  `decode_attention_kernel` and fused norm kernels appear in that role). The code predictor is part
  of each engine's model implementation, with no shared kernel to set. vLLM-Omni's is plain PyTorch
  (`vllm_omni/model_executor/models/common/qwen3_code_predictor.py`, with PyTorch's
  `scaled_dot_product_attention` and its own RMSNorm) that it runs through torch.compile by its own
  call. Under `TORCH_COMPILE_DISABLE=1` that call compiles nothing (its log: compiled region 0.2 s,
  no Inductor cache hits or misses, against 9.1 s and 2 misses in the matched arm), so the code
  predictor runs as one eager kernel per op. vLLM-Omni's Talker stage is 65% of its kernel time,
  and two thirds of that is eager elementwise, reduction, copy, `cat` and sort kernels. The counts
  fit the code predictor's five layers: 63,060 forward passes, each with five attention calls on
  PyTorch's FlashAttention-2 (`pytorch_flash::flash_fwd_kernel`, 315,300 calls), 21 RMSNorms built
  from `pow`, `mean`, `add`, `rsqrt` and `mul` kernels (1,324,260 calls of each), and two rotary
  embeddings per layer from `neg` and `cat` (630,600 calls). M\* and SGLang-Omni keep hand-written
  kernels at this site with torch.compile off, and vLLM-Omni does not. This site favors M\* and
  SGLang-Omni in this arm.
- Code2Wav convolutions: cuDNN picks `implicit_convolve_sgemm` for vLLM-Omni (9.0% of its kernel
  time over two shapes, 1.6 to 2.6 ms per call), and its xmma and CUTLASS fprop kernels for M\* and
  SGLang-Omni. Convolution is 10.6% of vLLM-Omni's kernel time, 4.3% of M\*'s and 1.6% of
  SGLang-Omni's. Each engine's Code2Wav is its own implementation of the network, and none exposes
  the convolution algorithm.
- vLLM-Omni's check is a torch-profiler trace because its Talker stage died under Nsight Systems
  (`unspecified launch failure`), as in the TTS category. Its server log shows FlashInfer with
  `decode_backend=flashinfer`, compilation mode NONE and Triton MoE (`TritonExperts`), and the trace
  agrees.

Same-kernel results next to the matched arm (`scripts/samekernel_headline.py`, mean of three
repeats, 2 GPUs). Peak is the highest throughput per GPU over the concurrencies, and the ratios
are M\* over each engine, so above 1 means M\* is ahead.

speech (audio s/s/GPU, 1/median TTFA in brackets)

| Engine | Arm | c=1 | Peak (c) | M\* / engine at c=1 | M\* / engine at peak |
|---|---|---|---|---|---|
| M\* | matched | 11.5 (9.61) | 126.4 (c=128) |  |  |
| vLLM-Omni | matched | 5.7 (6.03) | 58.9 (c=128) | 2.00 | 2.15 |
| SGLang-Omni | matched | 7.2 (4.70) | 91.5 (c=64) | 1.59 | 1.38 |
| M\* | samekernel | 9.5 (4.56) | 81.8 (c=128) |  |  |
| vLLM-Omni | samekernel | 3.0 (5.04) | 39.2 (c=128) | 3.18 | 2.08 |
| SGLang-Omni | samekernel | 7.4 (4.86) | 95.7 (c=64) | 1.28 | 0.85 |

text (tok/s/GPU, tok/s/user in brackets)

| Engine | Arm | c=1 | Peak (c) | M\* / engine at c=1 | M\* / engine at peak |
|---|---|---|---|---|---|
| M\* | matched | 142.1 (297.47) | 1271.0 (c=128) |  |  |
| vLLM-Omni | matched | 102.8 (220.45) | 1137.5 (c=128) | 1.38 | 1.12 |
| SGLang-Omni | matched | 104.9 (235.36) | 1118.0 (c=64) | 1.35 | 1.14 |
| vLLM | matched | 105.6 (229.90) | 2827.4 (c=128) | 1.34 | 0.45 |
| SGLang | matched | 129.1 (291.60) | 2755.2 (c=128) | 1.10 | 0.46 |
| M\* | samekernel | 128.3 (279.52) | 1066.1 (c=64) |  |  |
| vLLM-Omni | samekernel | 108.0 (234.22) | 1110.7 (c=128) | 1.19 | 0.96 |
| SGLang-Omni | samekernel | 104.6 (234.81) | 1122.4 (c=64) | 1.23 | 0.95 |
| vLLM | samekernel | 114.2 (251.61) | 2664.6 (c=128) | 1.12 | 0.40 |
| SGLang | samekernel | 129.2 (291.40) | 2734.1 (c=128) | 0.99 | 0.39 |

With the same kernels, torch.compile off and graphs only for decode and Code2Wav, M\* stays ahead at
c=1 in both workloads and against vLLM-Omni at every load. It loses its peak-throughput lead to
SGLang-Omni in speech (0.85x) and to both omni engines in text (0.95x and 0.96x). M\* gives up the
most from the matched arm (speech peak 126.4 to 81.8 audio s/s/GPU), since its matched config
compiles and captures prefill, encoders and Code2Wav. SGLang-Omni compiled nothing and captured
only decode and Code2Wav in the matched arm, so its numbers barely move. vLLM-Omni's speech halves
(58.9 to 39.2 at peak, 5.7 to 3.0 at c=1). Capturing its Code2Wav made no difference, and its text
throughput, which went through the same decode-kernel change, did not move. The kernel check points to the cause: with
torch.compile off, vLLM-Omni's code predictor runs as eager PyTorch kernels, while M\*'s and
SGLang-Omni's run hand-written kernels. No run isolates it further.

Share of each engine's kernel time in the kernels the arm shares, from the kernel check. The rest
goes to the unmatched sites listed above. vLLM-Omni's FA3 share is zero because its encoder ran from
cache in its captured pass, and its shared total is the lowest because its eager code predictor
adds kernel time that the others do not have.

| Engine | Triton fused MoE | FlashInfer attention | FA3 | cuBLAS GEMM | All shared |
|---|---|---|---|---|---|
| M\* | 24.8% | 7.6% | 0.1% | 16.4% | 48.9% |
| vLLM-Omni | 9.1% | 3.2% | 0.0% | 17.1% | 29.4% |
| SGLang-Omni | 20.9% | 6.5% | 0.4% | 22.5% | 50.2% |
| vLLM | 39.7% | 9.8% | 0.1% | 14.5% | 64.1% |
| SGLang | 32.9% | 8.5% | 0.1% | 12.0% | 53.5% |

The arm's settings per engine, the matched and unmatched sites, these shares and the headline above
are also in `results.json` under `same_kernel` (written by `scripts/samekernel_summary.py`, also
saved as `same_kernel/summary.json`). The per-engine kernel tables are
`same_kernel/<engine>_kernels.md`, from the CSVs in `same_kernel/csv/`.

### 1-GPU layout (extra, default arm only)

vLLM-Omni and SGLang-Omni both document a single-H200 deployment of the full speech pipeline, so
M\*'s 1-GPU config is measured too, after the 2-GPU arms. Each engine runs its documented 1-GPU
setup unchanged, and throughput is divided by one GPU. Commands are in
`configs/<engine>_default_1gpu.sh`.

- M\*: `mstar serve qwen3_omni --config configs/mstar/qwen3omni_colocated.yaml -O2`, its only
  one-GPU config for this model. Every node shares one GPU, with 176 Thinker KV pages and 256
  Talker KV pages of 128 slots. The config's comments size it for an 80 GB GPU. There is no H200
  variant, and it is measured as shipped.
- vLLM-Omni: the single-H200 profile `vllm_omni/deploy/qwen3_omni_moe_mrv2_h200.yaml` from
  `docs/design/qwen3_omni_mrv2_performance.md`, under NVIDIA MPS as its header asks. The overlay
  `configs/vllm-omni/qwen3_omni_moe_mrv2_h200_mps.yaml` sets only `cuda_mps: true`, vLLM-Omni's own
  switch for that (`docs/configuration/stage_configs.md`).
- SGLang-Omni: `sgl-omni serve --colocate --config qwen3_omni_colocated_h200.yaml`, the cookbook's
  colocated H200 row, with the config copied unchanged from the v0.2.0 tag. It gives the Thinker
  76.9% of the GPU's memory and the Talker 12.3%.
- vLLM and SGLang: the same commands as in the 2-GPU default arm with TP 1.

1-GPU results (mean of three repeats). vLLM-Omni, SGLang-Omni, vLLM and SGLang ran all three
rounds on Dec 5 between 2:22 and 8:22 AM ET. M\*'s first round ran on Dec 4 (10:20 to 11:04 AM)
as the first 1-GPU run and its other two on Dec 5 with the rest. Peak is the highest throughput per
GPU over the concurrencies, and the ratios are M\* over each engine.

speech (audio s/s/GPU, 1/median TTFA in brackets)

| Engine | Arm | c=1 | Peak (c) | M\* / engine at c=1 | M\* / engine at peak |
|---|---|---|---|---|---|
| M\* | default | 17.8 (7.00) | 63.6 (c=32) |  |  |
| vLLM-Omni | default | 10.3 (7.29) | 185.0 (c=128) | 1.73 | 0.34 |
| SGLang-Omni | default | 11.4 (0.78) | 140.9 (c=128) | 1.56 | 0.45 |

text (tok/s/GPU, tok/s/user in brackets)

| Engine | Arm | c=1 | Peak (c) | M\* / engine at c=1 | M\* / engine at peak |
|---|---|---|---|---|---|
| M\* | default | 294.7 (309.15) | 2550.0 (c=32) |  |  |
| vLLM-Omni | default | 176.2 (186.48) | 2404.2 (c=64) | 1.67 | 1.06 |
| SGLang-Omni | default | 223.2 (247.90) | 2357.9 (c=64) | 1.32 | 1.08 |
| vLLM | default | 227.7 (239.23) | 6340.0 (c=128) | 1.29 | 0.40 |
| SGLang | default | 244.9 (267.98) | 6129.1 (c=128) | 1.20 | 0.42 |

At one GPU M\* leads at c=1 in both workloads (1.56x to 1.73x in speech, 1.20x to 1.67x in text). In
speech it loses at high load: its throughput peaks at c=32 (63.6 audio s/s/GPU), while vLLM-Omni
reaches 185.0 and SGLang-Omni 140.9 at c=128. M\*'s 1-GPU config is the colocated one sized for an
80 GB GPU, with the 32-request decode cap (see Known asymmetries). In text M\* peaks at 2,550
tok/s/GPU at c=32, 1.06x and 1.08x the two omni engines and 0.40x and 0.42x plain vLLM and SGLang.
SGLang-Omni's colocated config has a median TTFA of 1.28 s at c=1 in all three repeats, against
0.21 s in its 2-GPU layout, which is why its c=1 interactivity is 0.78 here. One vLLM-Omni speech
request failed at c=64 (connection reset, 1 of 768 over the three repeats).

## Known asymmetries

- CUDA builds differ by install: M\* runs a CUDA 12.8 torch (the node's toolkit is 12.9 and M\*'s
  JIT-built MoE kernel compiles against it), the other engines CUDA 13.0 builds, each as its own
  install docs direct.
- Compile caches (Inductor, Triton, FlashInfer JIT, vLLM's compile cache) are kept warm across the
  three rounds for every engine alike. The first start of each engine filled its cache, and the
  later starts reloaded it. So kernel-selection noise between server processes is not sampled by
  the repeats.
- SGLang-Omni's text-only requests are shorter on average than the other engines' (natural end
  token against a forced 256 tokens, see Output checks). Its tokens per second and time per output
  token stay comparable, its requests per second do not, and none is reported.
- Layouts differ where the engines' documented 2-GPU layouts differ: for the text-only workload the
  omni engines run the Thinker on one GPU with the Talker GPU idle, while plain vLLM and SGLang
  split the Thinker over both GPUs with tensor parallelism. All five divide by two GPUs.
- In the 1-GPU layout M\*'s colocated config is sized for an 80 GB GPU. On the H200 it used 88,581 MiB
  of 143,771 MiB after startup. vLLM-Omni's and SGLang-Omni's 1-GPU profiles are written for the H200 and give
  their Thinkers most of its memory. M\*'s high-concurrency 1-GPU numbers are therefore those of a
  config made for a smaller GPU. It was not resized, because no M\* doc gives an H200 setting and
  the other engines run their documented profiles without changes.
