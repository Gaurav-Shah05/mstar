"""Exp 6: mean of the rounds per arm, layout and c from raw-x1211, with error and length checks."""
import collections, glob, json, os, statistics as st
rows = collections.defaultdict(list)
for p in glob.glob('raw-x1211/*/*/*/text/c*/r*.summary.json'):
    s = json.load(open(p))
    _, eng, arm, layout, _, c, _ = p.split(os.sep)
    rows[(layout, int(c[1:]), f'{eng}:{arm}')].append(s)
arms = ['mstar:cap128-base', 'mstar:cap128-1682', 'mstar:cap128-1688', 'mstar:cap128-1690', 'vllm:cap128']
bad = []
for k, r in rows.items():
    for s in r:
        if s['errors'] or s['exact_length_fraction'] != 1 or s['ok'] != s['requests']:
            bad.append((k, s['round'] if 'round' in s else '?', s['ok'], s['errors'], s['exact_length_fraction']))
print('points with errors or short outputs:', bad or 'none')
for layout in ('1gpu', '2gpu-tp2'):
    print(f'\n{layout}  tok/s mean of rounds [n] | tpot ms')
    print('c | ' + ' | '.join(a.split(':')[1] if a.startswith('mstar') else 'vllm' for a in arms) + ' | 1690/vllm | 1690/base')
    for c in sorted({k[1] for k in rows if k[0] == layout}):
        cells, tp = [], {}
        for a in arms:
            r = rows.get((layout, c, a), [])
            if not r:
                cells.append('-'); continue
            t = st.mean(x['tok_per_s'] for x in r); tp[a] = t
            lo, hi = min(x['tok_per_s'] for x in r), max(x['tok_per_s'] for x in r)
            cells.append(f"{t:.0f} [{len(r)}] {lo:.0f}-{hi:.0f} / {st.mean(x['tpot_s_p50'] for x in r)*1e3:.2f}")
        print(f'{c} | ' + ' | '.join(cells) + f" | {tp['mstar:cap128-1690']/tp['vllm:cap128']:.2f}x | {tp['mstar:cap128-1690']/tp['mstar:cap128-base']:.2f}x")
