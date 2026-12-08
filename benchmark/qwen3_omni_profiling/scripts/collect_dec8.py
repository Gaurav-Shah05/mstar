"""Collects every point and round of Exp 1 to Exp 4 into one results.json, and prints the
mean of the rounds per engine and concurrency."""

import argparse
import glob
import json
import os
import statistics

# Where each experiment's summaries live under the run directory, and which layouts belong to it.
EXPERIMENTS = {
    "exp1": ("raw", "1gpu", "Thinker on one GPU, every engine"),
    "exp2": ("raw", "2gpu-tp2", "Thinker at TP2 on two GPUs, every engine"),
    "exp3": ("raw-x1208", None, "M* with #1659 and #1660, one GPU and TP2, with vLLM rerun as a control"),
    "exp4": ("raw-x1209", None, "Same-kernel settings with #1659 and #1660, one GPU, M* and vLLM"),
}
FIELDS = (
    "requests", "ok", "errors", "exact_length_fraction", "wall_s", "tok_per_s", "tok_per_s_per_gpu",
    "tok_per_s_per_user", "ttft_s_p50", "ttft_s_p90", "tpot_s_p50", "tpot_s_p90", "e2e_s_p50", "e2e_s_p90",
)
HEADER = {
    "model": "Qwen/Qwen3-Omni-30B-A3B-Instruct@26291f793822fb6be9555850f06dfe95f2d7e695",
    "hardware": "2x H200 141 GB, GPUs 1 and 2 of efa-0 on mstar-slurm, the same two for every run",
    "engines": {
        "mstar": "dba434f05 (torch 2.11.0+cu128, FlashInfer 0.7.2)",
        "vllm": "vllm 0.34.0 (torch 2.14.0+cu130, FlashInfer 0.7.3)",
        "sglang": "sglang 1.0.0 (torch 2.14.1, FlashInfer 0.7.4)",
        "vllm-omni": "vllm-omni 0.34.0 on vllm 0.34.0, Thinker-only pipeline",
    },
    "workload": (
        "One Food-101 image (512 px or smaller) and one question, about 313 prompt tokens; greedy, exactly "
        "256 output tokens (ignore_eos). Closed loop: c requests in flight, warmup of c, then max(64, 4c) "
        "measured requests per point; 3 rounds with the engine order rotated."
    ),
    "throughput": "tok_per_s is output tokens over wall time, totalled over the GPUs the layout uses",
}


def points(run_dir):
    for exp, (sub, layout, _) in EXPERIMENTS.items():
        for path in sorted(glob.glob(os.path.join(run_dir, sub, "*", "*", "*", "text", "c*", "r*.summary.json"))):
            summary = json.load(open(path))
            parts = path.split(os.sep)
            if layout is not None and parts[-4] != layout:
                continue
            point = {
                "experiment": exp,
                "engine": summary["engine"],
                "settings": summary["arm"],
                "layout": summary["layout"],
                "gpus": summary["gpus"],
                "concurrency": summary["concurrency"],
                "round": summary["repeat"],
            }
            point.update({field: summary.get(field) for field in FIELDS})
            yield point


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default="/shared/bench-pareto-1204/omni-exp1207")
    parser.add_argument("--out", default="results.json")
    args = parser.parse_args()

    rows = list(points(args.run_dir))
    out = dict(HEADER, experiments={exp: desc for exp, (_, _, desc) in EXPERIMENTS.items()}, points=rows)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)

    groups = {}
    for row in rows:
        key = (row["experiment"], row["engine"], row["settings"], row["layout"])
        groups.setdefault(key, {}).setdefault(row["concurrency"], []).append(row)
    for (exp, engine, settings, layout), by_c in sorted(groups.items()):
        print(f"{exp} {engine} {settings} ({layout})")
        for c in sorted(by_c):
            rs = by_c[c]
            failed = sum(r["errors"] > 0 or (r["exact_length_fraction"] or 0) < 1 for r in rs)
            tok = statistics.mean(r["tok_per_s"] for r in rs)
            tpot = 1000 * statistics.mean(r["tpot_s_p50"] for r in rs)
            ttft = statistics.mean(r["ttft_s_p50"] for r in rs)
            print(f"  c{c:<4} rounds {len(rs)}  tok/s {tok:7.0f}  TPOT {tpot:6.2f} ms  TTFT {ttft:6.3f} s"
                  + (f"  {failed} round(s) with failed or short requests" if failed else ""))


if __name__ == "__main__":
    main()
