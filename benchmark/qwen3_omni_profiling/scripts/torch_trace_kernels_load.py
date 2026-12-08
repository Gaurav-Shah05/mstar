"""Per-kernel GPU time from torch.profiler chrome traces, as a cuda_gpu_kern_sum CSV.

    python torch_trace_kernels.py --dir <trace dir> --out kern.csv

For servers whose own /start_profile and /stop_profile drive torch.profiler (SGLang, SGLang-Omni):
every *.json or *.json.gz under --dir is read, and every event of category "kernel" counts (CUPTI
reports the kernels a CUDA graph replay launches one by one).
"""
import argparse
import csv
import gzip
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--dir", required=True)
p.add_argument("--out", required=True)
a = p.parse_args()
tot: dict[str, float] = {}
cnt: dict[str, int] = {}
files = sorted(f for f in Path(a.dir).rglob("*") if f.name.endswith((".json", ".json.gz")) and "trace" in f.name)
for f in files:
    op = gzip.open if f.name.endswith(".gz") else open
    with op(f, "rt") as fh:
        data = json.load(fh)
    for ev in data.get("traceEvents", []):
        if str(ev.get("cat", "")).lower() == "kernel" and "dur" in ev:
            n = ev.get("name", "?")
            tot[n] = tot.get(n, 0.0) + float(ev["dur"]) * 1000.0  # us -> ns
            cnt[n] = cnt.get(n, 0) + 1
all_ns = sum(tot.values()) or 1.0
with open(a.out, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["Time (%)", "Total Time (ns)", "Instances", "Avg (ns)", "Med (ns)", "Min (ns)", "Max (ns)", "StdDev (ns)", "Name"])
    for n, ns in sorted(tot.items(), key=lambda kv: -kv[1]):
        w.writerow([f"{100 * ns / all_ns:.1f}", int(ns), cnt[n], f"{ns / cnt[n]:.1f}", "", "", "", "", n])
print(f"{len(files)} trace files, {len(tot)} kernels, {all_ns / 1e6:.1f} ms of kernel time")
