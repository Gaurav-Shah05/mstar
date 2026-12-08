# Qwen3-Omni profiling

Setup, configs and results for the Qwen3-Omni text-throughput profiling. Every run used
mstar-slurm, 2× H200 141 GB per run. The scripts keep that cluster's paths
(`/shared/bench-pareto-1204`, `/workspace/root-bench`).

- `configs/dec5/`: launch commands from the first runs, one file per engine, setting and layout,
  with the M*, vLLM-Omni and SGLang-Omni YAMLs.
- `configs/dec8/`: launch commands for Exp 1 to Exp 4: the Thinker on one GPU per engine, the
  Thinker at TP2 on two GPUs, M* with #1659 and #1660, the same-kernel settings, and the c=64
  trace configs.
- `scripts/`: the client (`omni_bench.py`, on top of `benchmark.runner`), the round driver
  (`run_round.sh`), the Nsight captures (`profile_round.sh`, `x1207_profile.sh`), the GPU
  busy/idle split (`idle.py`), the job drivers (`x1207_driver.sbatch`, `x1208_driver.sbatch`,
  `x1209_driver.sbatch`), the M* trees for #1659 and #1660 (`apply_1659_1660.sh`), and the
  collectors (`collect_dec8.py`, `phase_timing.py`).
- `patches/thinker_decode_cap64.diff`: lets the Thinker capture decode graphs up to batch 64.
  Profiling only.
- `results/dec5/`: `results.json` (every point of the first runs), the methodology, the
  same-kernel rules, and its kernel tables and CSVs.
- `results/dec8/`: Exp 1 to Exp 4. Its README lists the files.

One round on the cluster, with the configs copied to the campaign's `configs/`:

```bash
ROUND=1 CONFIGS="x1207_mstar_cap64_1gpu x1207_vllm_tp1" sbatch scripts/run_round.sh
```
