# Exp 1 to Exp 4

- `results.json`: every point and round of the four experiments, with the per-point summary the client writes (tok/s, TPOT, TTFT, failed and short requests). `scripts/collect_dec8.py` builds it from the run directory and prints the mean of the rounds.
  - Exp 1: the Thinker on one GPU, every engine.
  - Exp 2: the Thinker at TP2 on two GPUs, every engine.
  - Exp 3: M* with #1659 and #1660, one GPU and TP2, with vLLM rerun as a control.
  - Exp 4: same-kernel settings with #1659 and #1660, one GPU, M* and vLLM.
- `phase_timing_c32.csv`: M*'s `MSTAR_PHASE_TIMING` log at c=32, Thinker on one GPU, averaged over the steps with 24 or more requests (`scripts/phase_timing.py`).
- `traces/c32/`, `traces/c64/`: per Nsight trace, the kernel table of the captured pass (`*_kern.csv`, from `scripts/kern_window.py`) and the Thinker GPU's busy and idle split (`*_idle.json`, from `scripts/idle.py`). The c=32 traces are M* with the cap64 patch, vLLM and SGLang. The c=64 traces are M* with #1659 and #1660, vLLM, and vLLM with same-kernel settings.

The `.nsys-rep` files are too large for the repository and are attached to the PR separately.
