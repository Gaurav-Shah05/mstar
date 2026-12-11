"""Per-kernel GPU time from torch.profiler chrome traces, as a cuda_gpu_kern_sum CSV.

    python torch_trace_kernels.py --dir <trace dir> --out kern.csv

Every *trace*.json or *trace*.json.gz under --dir is read, and every event of category "kernel"
counts (CUPTI reports the kernels a CUDA graph replay launches one by one). A .json.gz with its .json
still beside it is a compression in progress, so the .json is read instead.

The traces are streamed through grep rather than loaded whole, since one vLLM-Omni Talker trace ran to
32 GB of JSON. That relies on Kineto's layout of one key per line, with "cat" before "name" and "dur"
in each event.
"""
import argparse
import csv
import json
import shlex
import shutil
import subprocess
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--dir", required=True)
p.add_argument("--out", required=True)
a = p.parse_args()

files = sorted(f for f in Path(a.dir).rglob("*") if f.name.endswith((".json", ".json.gz")) and "trace" in f.name)
files = [f for f in files if not (f.name.endswith(".gz") and f.with_suffix("").exists())]
unzip = "pigz -dc" if shutil.which("pigz") else "zcat"
grep = "grep -F -A6 '\"cat\": \"kernel\"'"
tot: dict[str, float] = {}
cnt: dict[str, int] = {}
for f in files:
    if f.name.endswith(".gz"):
        cmd = f"{unzip} {shlex.quote(str(f))} | {grep}"
    else:
        cmd = f"{grep} {shlex.quote(str(f))}"
    proc = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, text=True, errors="replace")
    in_kernel, name, n_file = False, None, 0
    for line in proc.stdout:
        s = line.strip()
        if s.startswith('"cat":'):
            in_kernel, name = s.startswith('"cat": "kernel"'), None
        elif in_kernel and name is None and s.startswith('"name":'):
            name = json.loads(s[len('"name":'):].strip().rstrip(","))
        elif in_kernel and name is not None and s.startswith('"dur":'):
            ns = float(s[len('"dur":'):].strip().rstrip(",")) * 1000.0  # us -> ns
            tot[name] = tot.get(name, 0.0) + ns
            cnt[name] = cnt.get(name, 0) + 1
            in_kernel, name, n_file = False, None, n_file + 1
    proc.wait()
    print(f"{f}: {n_file} kernel events")

all_ns = sum(tot.values()) or 1.0
with open(a.out, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["Time (%)", "Total Time (ns)", "Instances", "Avg (ns)", "Med (ns)", "Min (ns)", "Max (ns)", "StdDev (ns)", "Name"])
    for n, ns in sorted(tot.items(), key=lambda kv: -kv[1]):
        w.writerow([f"{100 * ns / all_ns:.1f}", int(ns), cnt[n], f"{ns / cnt[n]:.1f}", "", "", "", "", n])
print(f"{len(files)} trace files, {len(tot)} kernels, {all_ns / 1e6:.1f} ms of kernel time")
