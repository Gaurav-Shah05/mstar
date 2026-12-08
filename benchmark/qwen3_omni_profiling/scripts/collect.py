"""Summarize raw/ into results.json.

One point per (engine, arm, layout, workload, concurrency), over the repeats that ran (round 0 is
the smoke test and is left out). Throughput is the mean of the repeats' throughputs; interactivity
is the reciprocal of the median over every successful request of every repeat (TTFA for speech,
time per output token for text); p50 and p90 pool the same requests. A point is marked failed when
any repeat's output check failed or more than 10% of its requests errored, and is then not a
frontier point.

    python collect.py --root /shared/bench-pareto-1204/omni
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
from collections import defaultdict


def pct(v, p):
    if not v:
        return None
    v = sorted(v)
    k = (len(v) - 1) * p / 100.0
    lo = int(k)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


ENGINE_INFO = {
    "mstar": {"version": "dba434f050f8503cc1d096d83961631ff5825930", "install": "envs/mstar/INSTALL.md"},
    "vllm-omni": {"version": "vllm-omni 0.34.0 on vllm 0.34.0", "install": "envs/vllm-omni/INSTALL.md"},
    "sglang-omni": {"version": "sglang-omni 0.2.0 (sglang 0.5.22)", "install": "envs/sglang-omni/INSTALL.md"},
    "vllm": {"version": "vllm 0.34.0", "install": "envs/vllm/INSTALL.md"},
    "sglang": {"version": "sglang 1.0.0", "install": "envs/sglang/INSTALL.md"},
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/shared/bench-pareto-1204/omni")
    args = ap.parse_args()
    root = args.root
    groups = defaultdict(list)
    for f in glob.glob(f"{root}/raw/*/*/*/*/c*/r*.summary.json"):
        s = json.load(open(f))
        if s["repeat"] < 1:
            continue
        d = os.path.dirname(f)
        layout_dir = d.split("/")[-3]
        groups[(s["engine"], s["arm"], layout_dir, s["workload"], s["concurrency"])].append((s, d))

    points = []
    nodes, drivers = set(), set()
    for jf in glob.glob(f"{root}/logs/job-*/hw/info.txt"):
        txt = open(jf).read()
        for line in txt.splitlines():
            if line.startswith("node: "):
                nodes.add(line[6:].strip())
            if "NVIDIA H200" in line and "," in line:
                drivers.add(line.split(",")[3].strip())
    for key in sorted(groups):
        engine, arm, layout_dir, workload, c = key
        reps = sorted(groups[key], key=lambda x: x[0]["repeat"])
        lines, quals = [], []
        for s, d in reps:
            r = s["repeat"]
            lines += [json.loads(x) for x in open(f"{d}/r{r}.jsonl")]
            qf = f"{d}/r{r}.quality.json"
            quals.append(json.load(open(qf)) if os.path.exists(qf) else None)
        ok = [x for x in lines if x["ok"]]
        s0 = reps[0][0]
        errors = sum(s["errors"] for s, _ in reps)
        requests = sum(s["requests"] for s, _ in reps)
        if workload == "speech":
            thr = [s["audio_s_per_s_per_gpu"] for s, _ in reps]
            ttfa = [x["ttfa_s"] for x in ok if x["ttfa_s"] is not None]
            inter = 1.0 / pct(ttfa, 50) if ttfa else None
            unit_t, unit_i = "audio seconds per second per GPU", "1 / median time to first audio (1/s)"
            fields = ["ttft_s", "ttfa_s", "e2e_s", "audio_s", "rtf", "output_tokens", "streaming_viability"]
            scored = [q for q in quals if q and q.get("scored")]
            wers = []
            for s, d in reps:
                wf = f"{d}/r{s['repeat']}.wer.jsonl"
                if os.path.exists(wf):
                    wers += [json.loads(x)["wer"] for x in open(wf) if json.loads(x)["wer"] is not None]
            quality = {
                "metric": "WER of each answer's audio against its own text (whisper-large-v3-turbo)",
                "value": statistics.mean(wers) if wers else None,
                "median": statistics.median(wers) if wers else None,
                "above_0.5_fraction": (sum(1 for w in wers if w > 0.5) / len(wers)) if wers else None,
                "passed": bool(scored) and len(scored) == len(reps) and all(q["passed"] for q in scored),
            }
        else:
            thr = [s["tok_per_s_per_gpu"] for s, _ in reps]
            tpot = [x["tpot_s"] for x in ok if x["tpot_s"] is not None]
            inter = 1.0 / pct(tpot, 50) if tpot else None
            unit_t, unit_i = "output tokens per second per GPU", "output tokens per second per user (1 / median TPOT)"
            fields = ["ttft_s", "tpot_s", "e2e_s", "output_tokens"]
            exact = [x["output_tokens"] == 256 for x in ok]
            quality = {
                "metric": "fraction of requests with exactly 256 output tokens (the rest must end at the model's end token)",
                "value": (sum(exact) / len(exact)) if exact else None,
                "output_tokens_mean": (statistics.mean(x["output_tokens"] for x in ok)) if ok else None,
                "passed": all(q and q["passed"] for q in quals),
            }
        # a repeat whose output check has not run yet (its round still running, or its job ended
        # before the check) is reported as unchecked, not as failed
        unchecked = [s["repeat"] for (s, _), q in zip(reps, quals) if q is None]
        quality["unchecked_repeats"] = unchecked
        if unchecked:
            checked_ok = all(q["passed"] for q in quals if q)
            quality["passed"] = None if checked_ok else False
            failed = (not checked_ok) or errors > 0.1 * requests
        else:
            failed = (not quality["passed"]) or errors > 0.1 * requests
        points.append({
            "engine": engine, "arm": arm, "layout": s0["layout"], "gpus": s0["gpus"], "workload": workload,
            "concurrency": c, "repeats": len(reps),
            "throughput_per_gpu": statistics.mean(thr) if thr and None not in thr else None,
            "throughput_per_gpu_per_repeat": thr, "throughput_unit": unit_t,
            "interactivity": inter, "interactivity_unit": unit_i,
            "p50": {f: pct([x[f] for x in ok if x.get(f) is not None], 50) for f in fields},
            "p90": {f: pct([x[f] for x in ok if x.get(f) is not None], 90) for f in fields},
            "quality": quality, "errors": errors, "requests": requests, "failed": failed,
            "error_messages": sorted({str(x.get("error"))[:300] for x in lines if not x["ok"]})[:5],
            "raw": f"raw/{engine}/{arm}/{layout_dir}/{workload}/c{c}/",
        })

    failures = []
    for ff in sorted(glob.glob(f"{root}/logs/job-*/failures.jsonl")):
        for line in open(ff):
            x = json.loads(line)
            if x.get("round", 1) >= 1:
                x["log"] = os.path.relpath(x["log"], root) if x.get("log", "").startswith(root) else x.get("log")
                failures.append(x)
    # failures and workarounds found outside the measured rounds (smoke tests, API limits)
    mf = f"{root}/failures_manual.json"
    if os.path.exists(mf):
        failures += json.load(open(mf))
    for p in points:
        if p["failed"]:
            failures.append({"engine": p["engine"], "arm": p["arm"], "layout": p["layout"], "workload": p["workload"],
                             "what": f"c={p['concurrency']}: output check failed or >10% errors "
                                     f"({p['errors']}/{p['requests']} errors, quality {p['quality']})",
                             "log": p["raw"]})
    out = {
        "category": "omni",
        "model": "Qwen/Qwen3-Omni-30B-A3B-Instruct@26291f793822fb6be9555850f06dfe95f2d7e695",
        "hardware": f"8x H200 141 GB node, {', '.join(sorted(nodes)) or '?'}, driver {', '.join(sorted(drivers)) or '?'}, "
                    f"CUDA 13.0 (driver); GPU clocks unlocked",
        "engines": ENGINE_INFO,
        "workloads": {
            "speech": "spoken reply: one Food-101 image plus a short question in, streamed text and 24 kHz audio out; "
                      "Thinker greedy, max_tokens 256, natural end; Talker at each engine's default sampling",
            "text": "text-only Thinker: the same kind of prompts (other images), text out, exactly 256 tokens "
                    "(max_tokens 256, ignore_eos), greedy",
        },
        "points": points,
        "failures": failures,
    }
    # the same-kernel arm's settings, site lists and headline, from scripts/samekernel_summary.py
    sk = f"{root}/same_kernel/summary.json"
    if os.path.exists(sk):
        out["same_kernel"] = json.load(open(sk))
    with open(f"{root}/results.json", "w") as f:
        json.dump(out, f, indent=1)
    print(f"{len(points)} points, {len(failures)} failures -> {root}/results.json")


if __name__ == "__main__":
    main()
