"""M* against each engine at c=1 and at peak throughput, matched arm next to same-kernel arm, 2 GPUs.

    python samekernel_headline.py results.json [layout] [arm ...]

With a layout and arms, the same table for those (for example "1 GPU" default).

Peak is the highest mean throughput per GPU over the concurrencies that passed their checks.
Ratios are M* over the engine, so above 1 means M* is ahead.
"""
import json
import sys

NAMES = {"mstar": "M*", "vllm-omni": "vLLM-Omni", "sglang-omni": "SGLang-Omni", "vllm": "vLLM", "sglang": "SGLang"}


def pick(points, eng, arm, wl, layout="2 GPU"):
    pts = [p for p in points if p["engine"] == eng and p["arm"] == arm and p["workload"] == wl
           and p["layout"] == layout and not p["failed"] and p["throughput_per_gpu"]]
    if not pts:
        return None, None
    c1 = next((p for p in pts if p["concurrency"] == 1), None)
    peak = max(pts, key=lambda p: p["throughput_per_gpu"])
    return c1, peak


def main(path, layout="2 GPU", arms=("matched", "samekernel")):
    pts = json.load(open(path))["points"]
    for wl, unit in (("speech", "audio s/s/GPU, 1/median TTFA in brackets"), ("text", "tok/s/GPU, tok/s/user in brackets")):
        print(f"\n{wl} ({unit})\n")
        print("| Engine | Arm | c=1 | Peak (c) | M* / engine at c=1 | M* / engine at peak |")
        print("|---|---|---|---|---|---|")
        for arm in arms:
            m1, mp = pick(pts, "mstar", arm, wl, layout)
            for eng in NAMES:
                c1, pk = pick(pts, eng, arm, wl, layout)
                if c1 is None:
                    continue
                r1 = f"{m1['throughput_per_gpu'] / c1['throughput_per_gpu']:.2f}" if m1 and eng != "mstar" else ""
                rp = f"{mp['throughput_per_gpu'] / pk['throughput_per_gpu']:.2f}" if mp and eng != "mstar" else ""
                print(f"| {NAMES[eng]} | {arm} | {c1['throughput_per_gpu']:.1f} ({c1['interactivity']:.2f}) | "
                      f"{pk['throughput_per_gpu']:.1f} (c={pk['concurrency']}) | {r1} | {rp} |")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0] if a else "results.json", *([a[1], tuple(a[2:])] if len(a) > 2 else []))
