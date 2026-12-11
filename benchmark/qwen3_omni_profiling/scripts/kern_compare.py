"""Kernel time per output token by kind, for traces of one workload: label=kern.csv,idle.json pairs.

    python kern_compare.py mstar=csv/a_kern.csv,idle/a.json vllm=csv/b_kern.csv,idle/b.json

The kernel table and the busy/idle split come from x1207_profile.sh, over the same window.
"""
import csv, json, re, sys
KINDS = [
    ("MoE GEMM", r"fused_moe|moe_mm|grouped_gemm|cutlass.*moe"),
    ("MoE routing", r"topk|moe_align|align_block|moe_sum|count_and_sort|sort|gating|router|expert"),
    ("attention", r"flashinfer|xqa|kernel_mha|flash_fwd|fmha|attention|paged|merge_state"),
    ("dense GEMM", r"gemm|nvjet|sm90_xmma|cutlass|cublas|triton_tem|_mm_|mm_kernel|splitK|gemv"),
    ("norm", r"rms|norm"),
    ("rope", r"rope|rotary"),
    ("sampling", r"sampl|softmax|argmax|top_p|top_k|multinomial|logits"),
    ("copy/fill", r"copy|memcpy|fill|cat|index|gather|scatter|elementwise|vectorized|unrolled"),
    ("fused elementwise", r"triton_poi|triton_red|triton_per|act_and_mul|silu|gelu"),
]
rows = {}
for arg in sys.argv[1:]:
    label, files = arg.split("=", 1)
    kern_csv, idle_json = files.split(",")
    idle = json.load(open(idle_json))
    tokens = idle["tok_per_s"] * idle["window_s"]
    by = {}
    total = 0.0
    for r in csv.DictReader(open(kern_csv)):
        ns = float(r["Total Time (ns)"]); total += ns
        kind = next((k for k, pat in KINDS if re.search(pat, r["Name"], re.I)), "other")
        by[kind] = by.get(kind, 0.0) + ns
    rows[label] = (by, total, tokens, idle)
labels = list(rows)
print("µs per output token | " + " | ".join(labels))
for kind in [k for k, _ in KINDS] + ["other"]:
    print(f"{kind} | " + " | ".join(f"{rows[l][0].get(kind, 0) / rows[l][2] / 1e3:.1f}" for l in labels))
print("all kernels | " + " | ".join(f"{rows[l][1] / rows[l][2] / 1e3:.1f}" for l in labels))
print("GPU idle | " + " | ".join(f"{rows[l][3]['idle_ms_per_token'] * 1e3:.1f}" for l in labels))
print("tok/s in the traced pass | " + " | ".join(f"{rows[l][3]['tok_per_s']:.0f}" for l in labels))
