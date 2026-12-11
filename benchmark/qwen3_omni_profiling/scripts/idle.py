"""GPU busy and idle time per device inside a wall-clock window of an nsys capture.

    python idle.py --sqlite rep.sqlite --t0 <UTC epoch ns> --t1 <UTC epoch ns> --raw r1.jsonl

Busy is the union of kernel intervals, so overlapping kernels count once, and idle is the rest
of the window. The window is trimmed at both ends (client start, final drain). Per-token figures
use the measured requests' tokens per second from the client records.
"""
import argparse
import json
import sqlite3

p = argparse.ArgumentParser()
p.add_argument("--sqlite", required=True)
p.add_argument("--t0", type=int, required=True)
p.add_argument("--t1", type=int, required=True)
p.add_argument("--raw", required=True)
p.add_argument("--trim-head-s", type=float, default=10.0)
p.add_argument("--trim-tail-s", type=float, default=5.0)
a = p.parse_args()

db = sqlite3.connect(a.sqlite)
base = db.execute("SELECT utcEpochNs FROM TARGET_INFO_SESSION_START_TIME").fetchone()[0]
lo = a.t0 - base + int(a.trim_head_s * 1e9)
hi = a.t1 - base - int(a.trim_tail_s * 1e9)
rows = db.execute(
    "SELECT deviceId, start, end FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE end > ? AND start < ? ORDER BY deviceId, start",
    (lo, hi)).fetchall()
buckets = [(0, 5e3, "<5us"), (5e3, 20e3, "5-20us"), (20e3, 100e3, "20-100us"), (100e3, 1e6, "0.1-1ms"), (1e6, float("inf"), ">1ms")]

per_device = {}
for dev, s, e in rows:
    per_device.setdefault(dev, []).append((max(s, lo), min(e, hi)))
devices = {}
for dev, iv in per_device.items():
    busy, gaps = 0, []
    cur_s, cur_e = iv[0]
    for s, e in iv[1:]:
        if s > cur_e:
            busy += cur_e - cur_s
            gaps.append(s - cur_e)
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    busy += cur_e - cur_s
    devices[str(dev)] = {
        "kernels": len(iv),
        "kernel_ms": sum(e - s for s, e in iv) / 1e6,
        "busy_ms": busy / 1e6,
        "idle_ms": (hi - lo - busy) / 1e6,
        "busy_frac": busy / (hi - lo),
        "gaps": {name: {"count": sum(1 for g in gaps if b0 <= g < b1), "ms": sum(g for g in gaps if b0 <= g < b1) / 1e6}
                 for b0, b1, name in buckets},
    }

recs = [json.loads(line) for line in open(a.raw)]
ok = [r for r in recs if r.get("ok")]
tokens = sum(r["output_tokens"] for r in ok)
wall = max(r["start_s"] + r["e2e_s"] for r in ok) - min(r["start_s"] for r in ok)
tok_per_s = tokens / wall
thinker = max(devices, key=lambda d: devices[d]["busy_ms"])
frac = devices[thinker]["busy_frac"]
print(json.dumps({
    "window_s": (hi - lo) / 1e9,
    "requests_ok": len(ok),
    "tok_per_s": tok_per_s,
    "thinker_device": thinker,
    "ms_per_token": 1e3 / tok_per_s,
    "busy_ms_per_token": frac * 1e3 / tok_per_s,
    "idle_ms_per_token": (1 - frac) * 1e3 / tok_per_s,
    "devices": devices,
}, indent=1))
