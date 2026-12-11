"""Exp 8: the stack through #1697 against vLLM and SGLang (raw-x1213), with Exp 7's #1690 and vLLM (raw-x1212) beside it."""
import collections, glob, json, os, statistics as st
rows = collections.defaultdict(list)
for root, tag in (('raw-x1213', ''), ('raw-x1212', '@x1212')):
    for p in glob.glob(f'{root}/*/*/*/text/c*/r*.summary.json'):
        s = json.load(open(p))
        _, eng, arm, layout, _, c, _ = p.split(os.sep)
        rows[(layout, int(c[1:]), f'{eng}:{arm}{tag}')].append(s)
bad = []
for k, r in rows.items():
    if k[2].endswith('@x1212'):
        continue
    if len(r) != 3:
        bad.append((k, 'rounds', len(r)))
    for s in r:
        if s['errors'] or s['exact_length_fraction'] != 1 or s['ok'] != s['requests']:
            bad.append((k, s.get('round', '?'), s['ok'], s['requests'], s['errors'], s['exact_length_fraction']))
print('problems:', bad or 'none')
def m(layout, c, a, f='tok_per_s'):
    r = rows.get((layout, c, a), [])
    return (st.mean(x[f] for x in r), min(x[f] for x in r), max(x[f] for x in r)) if r else None
for layout in ('1gpu', '2gpu-tp2'):
    print(f'\n{layout}: c | stack mean (min-max) tpot | vllm | sglang | stack/best other | #1690@x1212 | stack/#1690 | vllm@x1212 | vllm x1213/x1212')
    for c in sorted({k[1] for k in rows if k[0] == layout}):
        s, v, g = m(layout, c, 'mstar:cap128-stack1697'), m(layout, c, 'vllm:cap128'), m(layout, c, 'sglang:cap128')
        p, v2 = m(layout, c, 'mstar:cap128-1690@x1212'), m(layout, c, 'vllm:cap128@x1212')
        tp = m(layout, c, 'mstar:cap128-stack1697', 'tpot_s_p50')[0] * 1e3
        best = max((v[0], 'vllm'), (g[0], 'sglang'))
        print(f'{c} | {s[0]:.0f} ({s[1]:.0f}-{s[2]:.0f}) {tp:.2f}ms | {v[0]:.0f} ({v[1]:.0f}-{v[2]:.0f}) | {g[0]:.0f} ({g[1]:.0f}-{g[2]:.0f}) | {s[0]/best[0]:.3f}x {best[1]} | {p[0]:.0f} | {s[0]/p[0]:.3f}x | {v2[0]:.0f} | {v[0]/v2[0]:.3f}x')
