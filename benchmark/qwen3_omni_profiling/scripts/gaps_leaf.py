"""For the Thinker GPU's idle gaps over 1 ms: on each thread of the worker that runs the Thinker, the innermost NVTX range open during the gap, and the CUDA runtime calls on those threads during it."""
import bisect, collections, sqlite3, sys
sq, win = sys.argv[1], sys.argv[2]
db = sqlite3.connect(sq)
t0, t1 = (int(x) for x in open(win).read().split())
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
rows = db.execute('SELECT e.start, e.end, coalesce(e.text, s.value), e.globalTid FROM NVTX_EVENTS e LEFT JOIN StringIds s ON e.textId = s.id WHERE e.end IS NOT NULL AND e.end > ? AND e.start < ?', (lo, hi)).fetchall()
pid = lambda g: (g >> 24) & 0xFFFFFF
wpid = {pid(g) for _, _, n, g in rows if n and n.startswith('worker[worker_1]')}
names = dict(db.execute('SELECT t.globalTid, s.value FROM ThreadNames t JOIN StringIds s ON t.nameId = s.id').fetchall())
by_tid = collections.defaultdict(list)
for s, e, n, g in rows:
    if pid(g) in wpid:
        by_tid[g].append((s, e, n))
print('gaps', len(gaps), 'gap_ms', round(gap_ns / 1e6), 'worker pids', wpid)
for g, rs in by_tid.items():
    rs.sort()
    starts = [r[0] for r in rs]
    maxlen = max(e - s for s, e, _ in rs)
    leaf = collections.Counter()
    for gs, ge in gaps:
        i = bisect.bisect_left(starts, gs - maxlen)
        opn = []
        while i < len(rs) and rs[i][0] < ge:
            if rs[i][1] > gs:
                opn.append(rs[i])
            i += 1
        pts = sorted({gs, ge} | {max(gs, s) for s, _, _ in opn} | {min(ge, e) for _, e, _ in opn})
        for a, b in zip(pts, pts[1:]):
            m = (a + b) / 2
            inner = [r for r in opn if r[0] <= m < r[1]]
            leaf[max(inner, key=lambda r: (r[0], -r[1]))[2] if inner else '(no range)'] += b - a
    tot = sum(v for n, v in leaf.items() if n != '(no range)')
    if tot < 0.05 * gap_ns:
        continue
    print('\n== thread', names.get(g, g), 'ranges', len(rs))
    for n, v in leaf.most_common(14):
        print(f'  {v / gap_ns:6.1%}  {n}')
    api = db.execute('SELECT r.start, r.end, s.value FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON r.nameId = s.id WHERE r.globalTid = ? AND r.end > ? AND r.start < ? ORDER BY r.start', (g, lo, hi)).fetchall()
    ast = [a[0] for a in api]
    c = collections.Counter()
    for gs, ge in gaps:
        i = max(0, bisect.bisect_left(ast, gs) - 50)
        while i < len(api) and api[i][0] < ge:
            ov = min(api[i][1], ge) - max(api[i][0], gs)
            if ov > 0:
                c[api[i][2]] += ov
            i += 1
    if c:
        print('  cuda runtime calls during gaps:', ', '.join(f'{n} {v / gap_ns:.1%}' for n, v in c.most_common(6)))
