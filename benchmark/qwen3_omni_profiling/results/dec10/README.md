# Exp 5 to Exp 8

- `results.json`: every point and round of the four experiments, with the per-point summary the client writes. `scripts/collect_dec10.py` builds it from the run directory and prints the mean of the rounds.
  - Exp 5: the same questions with no image, M* with #1659 and #1660 and vLLM, one GPU and TP2.
  - Exp 6: cap 128 on every engine. M*, then #1682, #1688 and #1690 stacked on #1659 and #1660, and vLLM.
  - Exp 7: cap 128. M* with #1690, M* with the mixed-step split, vLLM, SGLang and vLLM-Omni's Thinker-only pipeline.
  - Exp 8: cap 128. M* with #1659 to #1697 stacked, vLLM and SGLang.
- `phase_timing_c64.csv`: M*'s `MSTAR_PHASE_TIMING` log at c=64, Thinker on one GPU, with #1659 and #1660 (`scripts/phase_timing.py --min-bs 0`).
- `gaps_c64.json`: each idle gap over 1 ms on the Thinker's GPU in the c=64 NVTX trace, matched to the worker phases open during it (`scripts/gaps.py`).
- `traces/c64/`: the kernel table and busy/idle split of that NVTX trace.
- `traces/c128/`: per Nsight trace at c=128, Thinker on one GPU, the kernel table (`*_kern.csv`), the busy/idle split (`*_idle.json`) and the paged prefill attention calls (`*_prefill_calls.txt`, from `scripts/prefill_calls.py`). The traces are M* with #1682, #1688, #1690 and the split, and vLLM. `kern_compare_1682_vllm.txt` splits kernel time per output token by kind (`scripts/kern_compare.py`).

The M* trees are `dba434f05` with the diffs in `patches/dec10/`, applied by `scripts/make_trees_x1211.sh`. Exp 6 and 7 use the PR heads of Dec 9, and Exp 8 the final heads of #1659, #1660 and #1688 to #1697.
