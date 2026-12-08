"""Top 15 GPU kernels by time from an `nsys stats --report cuda_gpu_kern_sum` CSV, as markdown,
with each kernel put under a compute site by its name.

    python kernel_table.py <csv> <engine> <config> <workload>
"""
import csv
import re
import sys

SITES = [  # first match wins
    (r"norm.*rope|rope.*norm", "norm + rotary (fused)"),
    (r"rmsnorm|rms_norm|layernorm|layer_norm", "norm"),
    (r"rotary|rope", "rotary"),
    (r"fused_moe|moe_align|moe_sum|_route_align|trtllm.*moe|cutlass.*moe|_routed_gate_up|_down_kernel|act_and_mul|topk|expert", "MoE"),
    (r"FlashAttnFwdSm90|flash_fwd|flash::|fmha|flash_attn", "FlashAttention (FA2/FA3)"),
    (r"flashinfer|BatchPrefill|BatchDecode|Persistent|xqa|PrefillWithKVCache|DecodeWithKVCache", "FlashInfer attention"),
    (r"cudnn|convolve|fprop|dgrad|wgrad|convFwd|im2col", "convolution (Code2Wav, encoders)"),
    (r"nvjet|sm90_xmma|cutlass|gemm|gemv|cublas|Kernel2", "GEMM (cuBLAS / CUTLASS)"),
    (r"triton", "other Triton"),
    (r"rms|norm", "norm"),
    (r"nccl|allreduce|all_reduce|cross_device", "communication"),
]


def site(name):
    for pat, label in SITES:
        if re.search(pat, name, re.I):
            return label
    return "other"


def main(path, engine, cfg, workload):
    rows = list(csv.DictReader(open(path)))
    tkey = next(k for k in rows[0] if k.startswith("Time") and "%" in k)
    total_key = next(k for k in rows[0] if k.startswith("Total Time"))
    rows.sort(key=lambda r: float(r[total_key]), reverse=True)
    total = sum(float(r[total_key]) for r in rows)
    print(f"# {engine}: top 15 GPU kernels, same-kernel arm\n")
    print(f"Config `configs/{cfg}.sh`, {workload} workload, closed loop at c=8 (the 64-request captured pass after a discarded pass of 32), "
          f"traced from launch with Nsight Systems (`--cuda-graph-trace=node`, so kernels inside CUDA graphs count "
          f"one by one). Share is of all GPU kernel time in the capture, on both GPUs. {len(rows)} "
          f"distinct kernels, {total / 1e6:.1f} ms of kernel time in all.\n")
    print("| # | Share | Total ms | Calls | Site | Kernel |")
    print("|---|---|---|---|---|---|")
    for i, r in enumerate(rows[:15], 1):
        name = r["Name"].replace("|", "/")
        short = name if len(name) <= 140 else name[:137] + "..."
        print(f"| {i} | {float(r[total_key]) / total * 100:.1f}% | {float(r[total_key]) / 1e6:.1f} | "
              f"{r['Instances']} | {site(name)} | `{short}` |")
    by_site = {}
    for r in rows:
        by_site[site(r['Name'])] = by_site.get(site(r['Name']), 0.0) + float(r[total_key])
    print("\nAll kernels by site:\n")
    print("| Site | Share |")
    print("|---|---|")
    for k, v in sorted(by_site.items(), key=lambda kv: -kv[1]):
        print(f"| {k} | {v / total * 100:.1f}% |")


if __name__ == "__main__":
    main(*sys.argv[1:5])
