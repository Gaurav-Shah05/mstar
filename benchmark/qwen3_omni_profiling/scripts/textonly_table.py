import glob, json, os, statistics as st, collections
rows = collections.defaultdict(list)
for wl, root in (("textonly", "raw-x1210"), ("text", "raw-x1208")):
    for p in glob.glob(os.path.join(root, "*", "*", "*", wl, "c*", "r*.summary.json")):
        s = json.load(open(p))
        parts = p.split(os.sep)
        eng, layout, c = parts[1], parts[3], int(parts[5][1:])
        rows[(layout, c, eng, wl)].append(s)
for layout in ("1gpu", "2gpu-tp2"):
    print(layout)
    print("c | mstar_txt tok/s tpot | vllm_txt tok/s tpot | ratio_txt | mstar_img tok/s tpot | vllm_img tok/s tpot | ratio_img | n err exact")
    cs = sorted({k[1] for k in rows if k[0] == layout})
    for c in cs:
        out = [str(c)]
        ratios = {}
        info = []
        for wl in ("textonly", "text"):
            tp = {}
            for eng in ("mstar", "vllm"):
                r = rows.get((layout, c, eng, wl), [])
                if not r:
                    out.append("-"); continue
                t = st.mean(x["tok_per_s"] for x in r)
                tpot = st.mean(x["tpot_s_p50"] for x in r) * 1000
                tp[eng] = t
                out.append(f"{t:.0f} {tpot:.2f}")
                info.append(f"{eng[0]}{wl[4:5] or 't'}:{len(r)}/{sum(x['errors'] for x in r)}/{min(x['exact_length_fraction'] for x in r):.2f}")
            out.append(f"{tp['mstar']/tp['vllm']:.2f}x" if len(tp) == 2 else "-")
        out.append(" ".join(info))
        print(" | ".join(out))
