"""cudaGraphLaunch calls on the Thinker worker's GPU thread that overlap the Thinker GPU's idle gaps over 1 ms, by the node walk around them, with all graph launches' durations for comparison."""
import bisect, collections, sqlite3, statistics as st, sys
db = sqlite3.connect(sys.argv[1])
t0, t1 = (int(x) for x in open(sys.argv[2]).read().split())
base = db.execute('SELECT utcEpochNs FROM TARGET_INFO_SESSION_START_TIME').fetchone()[0]
lo, hi = t0 - base + 10 * 10**9, t1 - base - 5 * 10**9
k = db.execute('SELECT deviceId, start, end FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE end > ? AND start < ? ORDER BY deviceId, start', (lo, hi)).fetchall()
per = collections.defaultdict(list)
for d, s, e in k:
    per[d].append((max(s, lo), min(e, hi)))
th = max(per, key=lambda d: sum(e - s for s, e in per[d]))
gaps, iv = [], per[th]
cur = iv[0][1]
for s, e in iv[1:]:
    if s > cur and s - cur >= 10**6:
        gaps.append((cur, s))
    cur = max(cur, e)
gap_ns = sum(b - a for a, b in gaps)
walks = db.execute("SELECT e.start, e.end, coalesce(e.text, s.value), e.globalTid FROM NVTX_EVENTS e LEFT JOIN StringIds s ON e.textId = s.id WHERE e.end IS NOT NULL AND e.end > ? AND e.start < ? AND coalesce(e.text, s.value) LIKE 'worker[worker_1].node[%'", (lo, hi)).fetchall()
tid = collections.Counter(g for *_, g in db.execute("SELECT e.globalTid FROM NVTX_EVENTS e LEFT JOIN StringIds s ON e.textId = s.id WHERE coalesce(e.text, s.value) = 'engine.forward' AND e.start > ? AND e.start < ?", (lo, hi))).most_common(1)[0][0]
walks.sort()
ws = [w[0] for w in walks]
def walk_at(t):
    i = bisect.bisect_right(ws, t) - 1
    while i >= 0 and i > bisect.bisect_right(ws, t) - 20:
        if walks[i][0] <= t < walks[i][1]:
            return walks[i][2].split('node[')[1].split(']')[0]
        i -= 1
    return '(none)'
l = db.execute("SELECT r.start, r.end FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON r.nameId = s.id WHERE r.globalTid = ? AND s.value LIKE 'cudaGraphLaunch%' AND r.end > ? AND r.start < ? ORDER BY r.start", (tid, lo, hi)).fetchall()
dur = collections.defaultdict(list)
for s, e in l:
    dur[walk_at(s)].append((e - s) / 1e6)
for n, d in dur.items():
    d.sort()
    print(f'all launches  {n:14s} n={len(d):5d} mean={st.mean(d):.3f} ms p50={d[len(d)//2]:.3f} p95={d[int(len(d)*.95)]:.3f} max={d[-1]:.2f}')
ls = [x[0] for x in l]
ov = collections.Counter(); cnt = collections.Counter()
for gs, ge in gaps:
    i = max(0, bisect.bisect_left(ls, gs) - 5)
    while i < len(l) and l[i][0] < ge:
        o = min(l[i][1], ge) - max(l[i][0], gs)
        if o > 0:
            n = walk_at(l[i][0]); ov[n] += o; cnt[n] += 1
        i += 1
for n, v in ov.most_common():
    print(f'in gaps       {n:14s} {v / gap_ns:6.1%} of gap time, {cnt[n]} launches')
