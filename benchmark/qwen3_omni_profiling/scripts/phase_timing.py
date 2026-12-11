"""Averages the phase-timing lines an M* server prints under MSTAR_PHASE_TIMING, over the lines
whose mean batch size is at least --min-bs, and writes one row per phase sorted by mean time."""

import argparse
import csv
import re
import statistics
import sys

LINE = re.compile(r"phase-timing iter=\d+ bs=([\d.]+): (.*)")
PHASE = re.compile(r"([\w.]+): p50=([\d.]+)ms p95=([\d.]+)ms mean=([\d.]+)ms n=(\d+)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("log")
    parser.add_argument("--min-bs", type=float, default=24)
    parser.add_argument("--out", default="-")
    args = parser.parse_args()

    means, p95s, lines = {}, {}, 0
    for line in open(args.log):
        match = LINE.search(line)
        if not match or float(match.group(1)) < args.min_bs:
            continue
        lines += 1
        for name, _, p95, mean, _ in PHASE.findall(match.group(2)):
            means.setdefault(name, []).append(float(mean))
            p95s.setdefault(name, []).append(float(p95))

    out = sys.stdout if args.out == "-" else open(args.out, "w", newline="")
    writer = csv.writer(out)
    writer.writerow(["phase", "mean_ms", "p95_ms", "lines"])
    for name in sorted(means, key=lambda n: -statistics.mean(means[n])):
        writer.writerow([name, f"{statistics.mean(means[name]):.3f}", f"{statistics.mean(p95s[name]):.3f}",
                         len(means[name])])
    print(f"{lines} lines with bs >= {args.min_bs}", file=sys.stderr)


if __name__ == "__main__":
    main()
