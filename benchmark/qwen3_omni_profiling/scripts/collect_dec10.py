"""Collects every point and round of Exp 5 to Exp 8 into one results.json, and prints the mean of
the rounds per engine, settings, layout and concurrency."""

import argparse
import collections
import glob
import json
import os
import statistics

# Where each experiment's summaries live under the run directory, its workload directory, and its GPUs.
EXPERIMENTS = {
    "exp5": ("raw-x1210", "textonly", "GPUs 4 and 5",
             "The same questions with no image, M* with #1659 and #1660 and vLLM, one GPU and TP2"),
    "exp6": ("raw-x1211", "text", "GPUs 1 and 2",
             "Cap 128 on every engine: M*, then #1682, #1688 and #1690 stacked on #1659 and #1660, and vLLM"),
    "exp7": ("raw-x1212", "text", "GPUs 2 and 3",
             "Cap 128: M* with #1690, M* with the mixed-step split, vLLM, SGLang, vLLM-Omni Thinker-only"),
    "exp8": ("raw-x1213", "text", "GPUs 0 and 1",
             "Cap 128: M* with #1659 to #1697 stacked, vLLM, SGLang"),
}
FIELDS = (
    "requests", "ok", "errors", "exact_length_fraction", "wall_s", "tok_per_s", "tok_per_s_per_gpu",
    "tok_per_s_per_user", "ttft_s_p50", "ttft_s_p90", "tpot_s_p50", "tpot_s_p90", "e2e_s_p50", "e2e_s_p90",
)
HEADER = {
    "model": "Qwen/Qwen3-Omni-30B-A3B-Instruct@26291f793822fb6be9555850f06dfe95f2d7e695",
    "hardware": "2x H200 141 GB on efa-0 of mstar-slurm; each experiment's GPUs are under experiments",
    "engines": {
        "mstar": "dba434f05 (torch 2.11.0+cu128, FlashInfer 0.7.2) with the patches in patches/dec10/",
        "vllm": "vllm 0.34.0 (torch 2.14.0+cu130, FlashInfer 0.7.3)",
        "sglang": "sglang 1.0.0 (torch 2.14.1, FlashInfer 0.7.4)",
        "vllm-omni": "vllm-omni 0.34.0 on vllm 0.34.0, Thinker-only pipeline",
    },
    "workload": (
        "One Food-101 image (512 px or smaller) and one question, about 313 prompt tokens, or the question "
        "alone in Exp 5; greedy, exactly 256 output tokens (ignore_eos). Closed loop: c requests in flight, "
        "warmup of c, then max(64, 4c) measured requests per point; 3 rounds with the engine order rotated."
    ),
    "throughput": "tok_per_s is output tokens over wall time, totalled over the GPUs the layout uses",
}


def points(run_dir):
    for exp, (sub, workload, _, _) in EXPERIMENTS.items():
        pattern = os.path.join(run_dir, sub, "*", "*", "*", workload, "c*", "r*.summary.json")
        for path in sorted(glob.glob(pattern)):
            summary = json.load(open(path))
            point = {
                "experiment": exp,
                "engine": summary["engine"],
                "settings": summary["arm"],
                "layout": path.split(os.sep)[-4],
                "layout_label": summary["layout"],
                "gpus": summary["gpus"],
                "concurrency": summary["concurrency"],
                "round": summary["repeat"],
            }
            point.update({field: summary.get(field) for field in FIELDS})
            yield point


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=".")
    parser.add_argument("--out", default="results.json")
    args = parser.parse_args()
    rows = list(points(args.run_dir))
    experiments = {exp: {"gpus": gpus, "what": what} for exp, (_, _, gpus, what) in EXPERIMENTS.items()}
    json.dump({**HEADER, "experiments": experiments, "points": rows}, open(args.out, "w"), indent=1)
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(r["experiment"], r["layout"], r["engine"], r["settings"], r["concurrency"])].append(r)
    for key in sorted(groups):
        g = groups[key]
        bad = sum(1 for r in g if r["errors"] or r["exact_length_fraction"] != 1)
        print(*key, len(g), round(statistics.mean(r["tok_per_s"] for r in g)), f"bad={bad}", sep="\t")


if __name__ == "__main__":
    main()
