"""Per-kernel GPU time inside a wall-clock window of an nsys capture, as a cuda_gpu_kern_sum CSV.

    python kern_window.py --sqlite rep.sqlite --t0 <UTC epoch ns> --t1 <UTC epoch ns> --out kern.csv

For captures that trace from launch (nsys profile) rather than from `nsys start`: only kernels
that start inside [t0, t1) count. Kernel times in the export are ns from the session start, whose
UTC epoch is TARGET_INFO_SESSION_START_TIME.utcEpochNs.
"""
import argparse
import csv
import sqlite3

p = argparse.ArgumentParser()
p.add_argument("--sqlite", required=True)
p.add_argument("--t0", type=int, required=True)
p.add_argument("--t1", type=int, required=True)
p.add_argument("--out", required=True)
a = p.parse_args()
db = sqlite3.connect(a.sqlite)
base = db.execute("SELECT utcEpochNs FROM TARGET_INFO_SESSION_START_TIME").fetchone()[0]
lo, hi = a.t0 - base, a.t1 - base
rows = db.execute(
    "SELECT s.value, SUM(k.end - k.start), COUNT(*), MIN(k.end - k.start), MAX(k.end - k.start) "
    "FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.demangledName = s.id "
    "WHERE k.start >= ? AND k.start < ? GROUP BY s.value ORDER BY 2 DESC", (lo, hi)).fetchall()
total = sum(r[1] for r in rows) or 1
with open(a.out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["Time (%)", "Total Time (ns)", "Instances", "Avg (ns)", "Med (ns)", "Min (ns)", "Max (ns)", "StdDev (ns)", "Name"])
    for name, tot, n, mn, mx in rows:
        w.writerow([f"{100 * tot / total:.1f}", tot, n, f"{tot / n:.1f}", "", mn, mx, "", name])
print(f"{len(rows)} kernels, {total / 1e6:.1f} ms in the window of {(hi - lo) / 1e9:.1f} s")
