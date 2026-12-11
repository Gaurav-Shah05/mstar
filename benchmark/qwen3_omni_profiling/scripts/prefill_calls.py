"""The paged prefill attention calls in an nsys capture: duration, grid and graph-or-eager.

    python prefill_calls.py rep.sqlite rep.window
"""
import collections, sqlite3, statistics as st, sys
db = sqlite3.connect(sys.argv[1])
t0, t1 = (int(x) for x in open(sys.argv[2]).read().split())
base = db.execute('SELECT utcEpochNs FROM TARGET_INFO_SESSION_START_TIME').fetchone()[0]
lo, hi = t0 - base + 10 * 10**9, t1 - base - 5 * 10**9
cols = [r[1] for r in db.execute('PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)')]
graph_col = 'graphNodeId' if 'graphNodeId' in cols else None
q = ('SELECT k.start, k.end, k.gridX, k.gridY, k.gridZ, k.blockX, ' + (f'k.{graph_col}' if graph_col else 'NULL') +
     ', s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.demangledName = s.id '
     "WHERE k.start > ? AND k.end < ? AND s.value LIKE '%PrefillWithKVCacheKernel%' AND s.value LIKE '%PagedParams%'")
rows = db.execute(q, (lo, hi)).fetchall()
by = collections.defaultdict(list)
for s, e, gx, gy, gz, bx, g, name in rows:
    kind = 'sparse-paged(fa3)' if 'SparseCollectiveMainloop' in name else ('batch-paged(fa2)' if name.startswith('void flashinfer::BatchPrefill') else 'other-paged')
    by[(kind, 'graph' if g else 'eager', (gx, gy, gz), bx)].append((e - s) / 1e3)
for k, d in sorted(by.items(), key=lambda kv: -sum(kv[1])):
    d.sort()
    print(f'{k[0]:18s} {k[1]:5s} grid={k[2]} block={k[3]} n={len(d):6d} total={sum(d)/1e3:8.1f} ms  p10={d[len(d)//10]:7.1f}  p50={d[len(d)//2]:7.1f}  p90={d[int(len(d)*.9)]:7.1f} us')
