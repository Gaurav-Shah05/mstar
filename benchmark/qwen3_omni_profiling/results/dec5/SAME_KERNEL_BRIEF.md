# Same-kernel arm (added Dec 4, 5:30 PM ET)

Gaurav asked whether M*'s lead holds when every engine runs the same kernels. The matched arm only aligned the decoder attention backend, bf16, CUDA graphs and request caps. MoE kernels, encoder and ViT attention, BAGEL's LLM and DiT attention, codec kernels, torch.compile and CUDA graph coverage still differ (each category's METHODOLOGY.md lists them). This arm removes as many of those differences as the engines allow, and records the rest.

## Rules

1. For every compute site (decoder attention, encoder or ViT attention, DiT attention, MoE, codec or vocoder attention), pick one kernel that every engine in the comparison can run and set it on all of them. If a competitor can't run M*'s kernel, move M* to the competitor's kernel. M* may change through config or, if needed, a small local patch in a separate checkout at /shared/bench-pareto-1204/mstar-samekernel (branch `same-kernel` off dba434f05). Never patch a competitor. Never push or open a PR. Put the M* diff at same_kernel/mstar.diff in your category dir.
2. torch.compile off on every engine, so no Inductor-generated kernels differ. Keep CUDA graphs working without compile where the engine allows it (for vLLM, `-O0` with a decode-only full graph mode or its equivalent), and confirm it in the server log.
3. CUDA graphs on only for the steps every engine in the comparison can capture (usually decode), off everywhere else on every engine. If there is no common set, run every engine eager.
4. Same request caps, bf16, GPU count, inputs, output lengths, sampling and quality checks as the matched arm.
5. Verify, don't trust flags. For each engine, profile a few steady-state steps at c=8 (torch.profiler or nsys) and write the top 15 GPU kernels by time, with their share, to same_kernel/<engine>_kernels.md. A site whose kernel names still differ across engines is listed as unmatched, with the reason.
6. A site that no route can match is labeled unmatched, and the arm still runs.

## Sweep

c = 1, 8, 32, 128 (add 64 where the frontier bends), 3 repeats, engine order rotated per repeat. Failures recorded, not dropped.

## Output

- raw/<engine>/samekernel/..., and points in results.json with arm `samekernel`.
- A "Same-kernel arm" section in METHODOLOGY.md: the kernel table (engine by site), what changed in M* (link the diff), what stayed unmatched.
- A STATUS.md entry with the headline: M* against each engine at c=1 and at peak, same-kernel arm next to the matched arm.

## Limits

At most 2 GPUs per category and about 10 for the campaign. Queue this after your current work and don't cancel running repeats. Don't touch other people's jobs or priorities.

## Per category

- ASR: decoder FlashInfer on M*, vLLM and SGLang. SGLang-Omni can't leave FA3: move M*'s decoder to FA3 for that pair if M* has a route, otherwise label it unmatched. Encoder attention FA3 on every engine (M*'s ragged resource has a dense fa3 backend; check that vLLM's FlashAttention is its FA3 build on Hopper). Graphs decode-only on every engine (SGLang can't capture prefill), so turn off M*'s prefill and encoder graphs and SGLang-Omni's.
- TTS: Talker attention is FlashInfer already. Codec: if M*'s codec attention can run FlashAttention (what vLLM-Omni's Code2Wav runs), set it. The codec implementations themselves differ: record that. Compile off on all.
- Omni: Thinker and Talker attention are FlashInfer already. MoE: move M* to Triton fused MoE (vLLM-Omni's) or FlashInfer CUTLASS MoE (SGLang-Omni's) if M* has a backend for either. If it can run both, run M* twice so each pair shares a MoE kernel. Encoders: move M* to FlashAttention if the others run FLASH_ATTN for ViT and audio. Text-only vLLM and SGLang get the same MoE as M* where they allow it.
- BAGEL: vLLM-Omni's LLM attention can only be TRITON_ATTN or FLEX_ATTENTION. Check whether M* can run either; if not, label it unmatched. DiT attention: move M* to FlashAttention (vLLM-Omni's FLASH_ATTN). Compile off on M* (it compiles with max-autotune-no-cudagraphs). Denoising graphs are already off on both.
- Diffusion: DiT attention is FA3 already. Compile off on all three. Z-Image graphs batch-1 only on every engine (SGLang captures only batch 1); vLLM-Omni's capture fails, so also run all three eager and report both. vLLM-Omni can't batch Z-Image: compare it at c=1, and M* against SGLang at every c. Wan2.2: compile off on all, no graphs.
