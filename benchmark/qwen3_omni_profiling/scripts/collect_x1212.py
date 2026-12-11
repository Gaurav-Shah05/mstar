"""Exp 6: mean of the rounds per arm, layout and c from raw-x1212, with error and length checks."""
import collections, glob, json, os, statistics as st
rows = collections.defaultdict(list)
for p in glob.glob('raw-x1212/*/*/*/text/c*/r*.summary.json'):
    s = json.load(open(p))
    _, eng, arm, layout, _, c, _ = p.split(os.sep)
    rows[(layout, int(c[1:]), f'{eng}:{arm}')].append(s)
arms = ['mstar:cap128-1690split', 'mstar:cap128-1690', 'vllm:cap128', 'sglang:cap128', 'vllm-omni:cap128-thinker-only']
bad = []
for k, r in rows.items():
    for s in r:
        if s['errors'] or s['exact_length_fraction'] != 1 or s['ok'] != s['requests']:
            bad.append((k, s['round'] if 'round' in s else '?', s['ok'], s['errors'], s['exact_length_fraction']))
print('points with errors or short outputs:', bad or 'none')
for layout in ('1gpu', '2gpu-tp2'):
    print(f'\n{layout}  tok/s mean of rounds [n] | tpot ms')
    print('c | ' + ' | '.join(a.split(':')[1] if a.startswith('mstar') else 'vllm' for a in arms) + ' | best M*/best other')
    for c in sorted({k[1] for k in rows if k[0] == layout}):
        cells, tp = [], {}
        for a in arms:
            r = rows.get((layout, c, a), [])
            if not r:
                cells.append('-'); continue
            t = st.mean(x['tok_per_s'] for x in r); tp[a] = t
            lo, hi = min(x['tok_per_s'] for x in r), max(x['tok_per_s'] for x in r)
            cells.append(f"{t:.0f} [{len(r)}] {lo:.0f}-{hi:.0f} / {st.mean(x['tpot_s_p50'] for x in r)*1e3:.2f}")
        m = max(v for k, v in tp.items() if k.startswith('mstar')); o = max((v, k) for k, v in tp.items() if not k.startswith('mstar')); print(f'{c} | ' + ' | '.join(cells) + f' | {m/o[0]:.2f}x vs {o[1].split(":")[0]}')
