"""Matches the Thinker GPU's idle gaps in an nsys capture to the NVTX ranges active during them.

    python gaps.py --sqlite rep.sqlite --window rep.window [--min-gap-ms 1]

The window file holds the captured pass's start and end in UTC epoch ns, as x1207_profile.sh
writes it, trimmed at both ends like idle.py. For every NVTX range name, it reports the gap time
the range overlaps and how many gaps it touches. Ranges nest, so the overlaps don't add up to
the gap total: read each row as "this much idle time happened while this range was open".
"""
import argparse
import bisect
import json
import sqlite3

p = argparse.ArgumentParser()
p.add_argument("--sqlite", required=True)
p.add_argument("--window", required=True)
p.add_argument("--min-gap-ms", type=float, default=1.0)
p.add_argument("--trim-head-s", type=float, default=10.0)
p.add_argument("--trim-tail-s", type=float, default=5.0)
p.add_argument("--top", type=int, default=40)
a = p.parse_args()

db = sqlite3.connect(a.sqlite)
t0, t1 = (int(x) for x in open(a.window).read().split())
base = db.execute("SELECT utcEpochNs FROM TARGET_INFO_SESSION_START_TIME").fetchone()[0]
lo = t0 - base + int(a.trim_head_s * 1e9)
hi = t1 - base - int(a.trim_tail_s * 1e9)

kernels = db.execute(
    "SELECT deviceId, start, end FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE end > ? AND start < ? ORDER BY deviceId, start",
    (lo, hi)).fetchall()
per_device = {}
for dev, s, e in kernels:
    per_device.setdefault(dev, []).append((max(s, lo), min(e, hi)))
busy = {dev: sum(e - s for s, e in iv) for dev, iv in per_device.items()}
thinker = max(busy, key=busy.get)

gaps = []
iv = per_device[thinker]
cur_e = iv[0][1]
for s, e in iv[1:]:
    if s > cur_e and s - cur_e >= a.min_gap_ms * 1e6:
        gaps.append((cur_e, s))
    cur_e = max(cur_e, e)

ranges = db.execute(
    "SELECT e.start, e.end, coalesce(e.text, s.value) FROM NVTX_EVENTS e LEFT JOIN StringIds s ON e.textId = s.id "
    "WHERE e.end IS NOT NULL AND e.end > ? AND e.start < ? ORDER BY e.start", (lo, hi)).fetchall()
starts = [r[0] for r in ranges]
max_len = max((r[1] - r[0] for r in ranges), default=0)

overlap, touched = {}, {}
for gs, ge in gaps:
    seen = set()
    i = bisect.bisect_left(starts, gs - max_len)
    while i < len(ranges) and ranges[i][0] < ge:
        s, e, name = ranges[i]
        ov = min(e, ge) - max(s, gs)
        if ov > 0:
            overlap[name] = overlap.get(name, 0) + ov
            seen.add(name)
        i += 1
    for name in seen:
        touched[name] = touched.get(name, 0) + 1

gap_ns = sum(ge - gs for gs, ge in gaps)
rows = sorted(overlap, key=lambda n: -overlap[n])[: a.top]
print(json.dumps({
    "thinker_device": thinker,
    "window_s": (hi - lo) / 1e9,
    "nvtx_ranges": len(ranges),
    "gaps": len(gaps),
    "gap_ms": gap_ns / 1e6,
    "by_range": [{"range": n, "overlap_ms": round(overlap[n] / 1e6, 1),
                  "share_of_gap_time": round(overlap[n] / gap_ns, 3) if gap_ns else None,
                  "gaps_touched": touched[n]} for n in rows],
}, indent=1))
