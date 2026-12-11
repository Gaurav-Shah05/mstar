import glob, json, os, statistics as st
def load(root, settings, layout, wl='text'):
    out = {}
    for p in glob.glob(os.path.join(root, 'mstar', settings, layout, wl, 'c*', 'r*.summary.json')):
        c = int(p.split(os.sep)[-2][1:])
        out.setdefault(c, []).append(json.load(open(p)))
    return out
import sys
base = load('raw', sys.argv[1], '2gpu-tp2')
pr = load('raw-x1208', 'matched-1659-1660', '2gpu-tp2')
for c in sorted(set(base) | set(pr)):
    b, p = base.get(c, []), pr.get(c, [])
    def f(r, k): return st.mean(x[k] for x in r) if r else float('nan')
    print(c, len(b), len(p), 'tok/s', round(f(b,'tok_per_s')), round(f(p,'tok_per_s')), 'tpot_ms', round(f(b,'tpot_s_p50')*1000,2), round(f(p,'tpot_s_p50')*1000,2), 'ttft_ms', round(f(b,'ttft_s_p50')*1000), round(f(p,'ttft_s_p50')*1000), 'err', sum(x['errors'] for x in b+p), 'exact', min([x['exact_length_fraction'] for x in b+p] or [0]), 'arm', {x.get('arm') for x in b} , {x.get('arm') for x in p})
