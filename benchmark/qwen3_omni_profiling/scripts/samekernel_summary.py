"""Same-kernel arm summary: what was set, what matched, what did not, the kernel shares and the headline.

    python samekernel_summary.py --root /shared/bench-pareto-1204/omni

Writes same_kernel/summary.json, puts it into results.json under "same_kernel" (collect.py does the
same on every rerun), and prints the markdown tables used in METHODOLOGY.md and STATUS.md.
"""
import argparse
import csv
import json
import re

NAMES = {"mstar": "M*", "vllm-omni": "vLLM-Omni", "sglang-omni": "SGLang-Omni", "vllm": "vLLM", "sglang": "SGLang"}

# Kernels every engine in the arm runs at a site. cuBLAS comes from each engine's own build.
SHARED = [
    ("Triton fused MoE", lambda n: n == "fused_moe_kernel"),
    ("FlashInfer attention", lambda n: "flashinfer::" in n and re.search(
        r"BatchPrefillWithPagedKVCache|PersistentVariableLengthMergeStates|PrefillWithKVCache|BatchDecode", n)),
    ("FA3", lambda n: re.search(r"flash::(FlashAttnFwdSm90|FlashAttnFwdCombine|prepare_varlen_num_blocks)", n)),
    ("cuBLAS GEMM", lambda n: (n.startswith("nvjet") or re.search(r"gemm|gemv", n, re.I))
     and not re.search(r"cudnn|convolve|fprop|dgrad|wgrad|moe", n, re.I)),
]

STATIC = {
    "brief": "/shared/bench-pareto-1204/SAME_KERNEL_BRIEF.md",
    "arm": "samekernel, 2 GPUs, c = 1, 8, 32, 64, 128, three repeats with the engine order rotated, "
           "the matched arm's caps, inputs, sampling and output checks",
    "mstar_tree": "branch same-kernel of /shared/bench-pareto-1204/mstar-samekernel at "
                  "013b25224c98bdb0a50b97c6f9354740eefcb611, off dba434f05, never pushed",
    "mstar_diff": "same_kernel/mstar.diff",
    "changes": {
        "mstar": [
            "torch.compile off (TORCH_COMPILE_DISABLE=1, -O0)",
            "CUDA graphs only for Thinker decode, Talker decode and Code2Wav chunks (mstar.diff drops the "
            "prefill and encoder captures)",
            "Talker experts on the grouped Triton fused_moe_kernel at every batch size (MSTAR_KERNEL_TABLES="
            "same_kernel/mstar_tables) in place of per-pair GEMVs up to 7 tokens. The Thinker already used it.",
            "FlashInfer tensor-core decode for Thinker and Talker attention (decode_tensor_cores: true, its default)",
            "vision and audio encoder attention on FA3 (backend: dense, fa3-fwd 0.0.2) in place of FlashInfer "
            "ragged prefill",
            "max_concurrent_requests 64, the matched arm's cap",
        ],
        "vllm-omni": [
            "compilation mode 0 (NONE) on all three stages and TORCH_COMPILE_DISABLE=1",
            "CUDA graphs FULL_DECODE_ONLY for Thinker and Talker, FULL for Code2Wav",
            "FlashInfer attention with use_trtllm_attention false (tensor-core decode, not XQA)",
            "Triton fused MoE, its default",
            "max_num_seqs 64, 32 and 32 as in the matched arm",
            "no code changes",
        ],
        "sglang-omni": [
            "the matched arm's flags",
            "moe_runner_backend triton for Thinker and Talker",
            "SGLANG_FLASHINFER_USE_TENSOR_CORE=true",
            "audio-encoder layer CUDA graphs off, Code2Wav graph left on (its default)",
            "TORCH_COMPILE_DISABLE=1",
            "no code changes",
        ],
        "vllm": [
            "-O0 with cudagraph_mode FULL_DECODE_ONLY and TORCH_COMPILE_DISABLE=1",
            "FlashInfer attention with use_trtllm_attention false",
            "--moe-backend triton",
            "--mm-encoder-attn-backend FLASH_ATTN",
            "--max-num-seqs 64",
        ],
        "sglang": [
            "--attention-backend flashinfer with SGLANG_FLASHINFER_USE_TENSOR_CORE=true",
            "--moe-runner-backend triton",
            "--mm-attention-backend fa3",
            "--max-running-requests 64",
            "TORCH_COMPILE_DISABLE=1",
        ],
    },
    "kernel_check": {
        "method": "top 15 GPU kernels of a closed-loop pass at c=8 on the speech workload (omni engines) or the "
                  "text workload (vLLM, SGLang). M*, SGLang-Omni, vLLM and SGLang: Nsight Systems traced from "
                  "launch, 64-request captured pass after a discarded pass of 32 (scripts/profile_round.sh). "
                  "vLLM-Omni crashed under Nsight, so its own torch profiler on all three stages, 32-request "
                  "captured pass after a discarded pass of 32 (scripts/profile_torch_vllm_omni.sh).",
        "caveat": "both passes start at the first dataset row, so captured passes repeat some discarded requests "
                  "(all of them for vLLM-Omni) and engines that cache prefixes or encoder outputs skip that work. "
                  "The check shows which kernels run. Its prefill and encoder shares are lower than in the sweep.",
        "tables": {e: f"same_kernel/{e}_kernels.md" for e in NAMES},
        "csv": {e: f"same_kernel/csv/{e}_cuda_gpu_kern_sum.csv" for e in NAMES},
    },
    "matched_sites": [
        "MoE expert GEMMs, Thinker and Talker: Triton fused_moe_kernel in all five",
        "Thinker and Talker attention: FlashInfer BatchPrefillWithPagedKVCacheKernel with "
        "PersistentVariableLengthMergeStates, the tensor-core path, in all five",
        "encoder attention: FA3 flash::FlashAttnFwdSm90 in M*, SGLang-Omni, vLLM and SGLang. vLLM-Omni's "
        "encoder ran from cache in its captured pass, and its log selects FLASH_ATTN for the ViT, the setting "
        "under which plain vLLM ran FA3.",
        "dense linear layers: cuBLAS in all five, from each engine's own build (CUDA 12.8 torch for M*, 13.0 "
        "for the others)",
        "torch.compile: off in all five",
        "CUDA graphs: decode in all five and Code2Wav in the three omni engines. Prefill and encoders eager.",
    ],
    "unmatched_sites": [
        {"site": "MoE helpers (routing, token alignment, SwiGLU, top-k sum)",
         "kernels": "each engine's own CUDA or Triton kernels around the shared grouped GEMM",
         "why": "none of the engines exposes them as a choice"},
        {"site": "norms, rotary embedding, copies",
         "kernels": "M* and SGLang: FlashInfer fused add-RMSNorm and rotary. vLLM: its fused_add_rms_norm and "
                    "Triton mrope. SGLang-Omni: its fused norm_qkv_rope_store_kernel. vLLM-Omni: vLLM's kernels "
                    "in Thinker and Talker, eager PyTorch ops in the code predictor.",
         "why": "torch.compile is off and none exposes these kernels"},
        {"site": "Talker code predictor",
         "kernels": "M*: its Triton _cp_linear_kernel and _cp_attend_kernel (20% and 3% of its kernel time). "
                    "SGLang-Omni: its decode_attention_kernel and fused norms. vLLM-Omni: plain PyTorch run eagerly, "
                    "with PyTorch's FlashAttention-2 for attention and one kernel per op for RMSNorm and rotary.",
         "why": "part of each engine's model code. vLLM-Omni's version is fast only under its own torch.compile "
                "call, which TORCH_COMPILE_DISABLE=1 makes a no-op, so this site favors M* and SGLang-Omni.",
         "favors": ["mstar", "sglang-omni"]},
        {"site": "Code2Wav convolutions",
         "kernels": "vLLM-Omni: cuDNN implicit_convolve_sgemm (9.0% of its kernel time). M* and SGLang-Omni: "
                    "cuDNN xmma and CUTLASS fprop kernels.",
         "why": "each engine's Code2Wav is its own implementation and none exposes the convolution algorithm"},
        {"site": "fused_moe_kernel tile configs",
         "kernels": "each engine's own tuned table (M*'s moe_gemm table, vLLM's H200 configs), SGLang its defaults",
         "why": "the tables are part of each install"},
    ],
    "other_asymmetries": [
        "M*'s Thinker decode batch caps at 32 (its fixed capture list), the others at 64",
        "CUDA builds differ: CUDA 12.8 torch for M*, 13.0 for the others",
    ],
}


def pick(points, eng, arm, wl):
    pts = [p for p in points if p["engine"] == eng and p["arm"] == arm and p["workload"] == wl
           and p["layout"] == "2 GPU" and not p["failed"] and p["throughput_per_gpu"]]
    if not pts:
        return None
    c1 = next((p for p in pts if p["concurrency"] == 1), None)
    pk = max(pts, key=lambda p: p["throughput_per_gpu"])
    return {"c1_throughput_per_gpu": round(c1["throughput_per_gpu"], 2) if c1 else None,
            "c1_interactivity": round(c1["interactivity"], 3) if c1 else None,
            "peak_throughput_per_gpu": round(pk["throughput_per_gpu"], 2), "peak_concurrency": pk["concurrency"]}


def headline(points):
    out = {}
    for wl, unit in (("speech", "audio s/s/GPU, interactivity 1/median TTFA"), ("text", "tok/s/GPU, interactivity tok/s/user")):
        rows = []
        for arm in ("matched", "samekernel"):
            m = pick(points, "mstar", arm, wl)
            for eng in NAMES:
                r = pick(points, eng, arm, wl)
                if r is None:
                    continue
                r.update(engine=eng, arm=arm)
                if eng != "mstar" and m:
                    r["mstar_over_engine_c1"] = round(m["c1_throughput_per_gpu"] / r["c1_throughput_per_gpu"], 2)
                    r["mstar_over_engine_peak"] = round(m["peak_throughput_per_gpu"] / r["peak_throughput_per_gpu"], 2)
                rows.append(r)
        out[wl] = {"unit": unit, "rows": rows}
    return out


def kernel_shares(root):
    out = {}
    for eng in NAMES:
        rows = list(csv.DictReader(open(f"{root}/same_kernel/csv/{eng}_cuda_gpu_kern_sum.csv")))
        tot = sum(float(r["Total Time (ns)"]) for r in rows)
        by = {label: 0.0 for label, _ in SHARED}
        for r in rows:
            for label, f in SHARED:
                if f(r["Name"]):
                    by[label] += float(r["Total Time (ns)"])
                    break
        out[eng] = {k: round(v / tot, 3) for k, v in by.items()}
        out[eng]["all_shared"] = round(sum(by.values()) / tot, 3)
        out[eng]["kernel_ms"] = round(tot / 1e6, 1)
    return out


def fmt(v):
    return "" if v is None else f"{v:.2f}"


def main(root):
    res = json.load(open(f"{root}/results.json"))
    summ = dict(STATIC)
    summ["kernel_time_in_shared_kernels"] = kernel_shares(root)
    summ["headline"] = headline(res["points"])
    json.dump(summ, open(f"{root}/same_kernel/summary.json", "w"), indent=1)
    res["same_kernel"] = summ
    json.dump(res, open(f"{root}/results.json", "w"), indent=1)

    for wl, h in summ["headline"].items():
        print(f"\n{wl} ({h['unit']})\n")
        print("| Engine | Arm | c=1 | Peak (c) | M\\* / engine at c=1 | M\\* / engine at peak |")
        print("|---|---|---|---|---|---|")
        for r in h["rows"]:
            name = NAMES[r["engine"]].replace("*", "\\*")
            print(f"| {name} | {r['arm']} | {r['c1_throughput_per_gpu']:.1f} ({r['c1_interactivity']:.2f}) | "
                  f"{r['peak_throughput_per_gpu']:.1f} (c={r['peak_concurrency']}) | "
                  f"{fmt(r.get('mstar_over_engine_c1'))} | {fmt(r.get('mstar_over_engine_peak'))} |")
    print("\nShare of each engine's kernel time in the shared kernels\n")
    labels = [l for l, _ in SHARED]
    print("| Engine | " + " | ".join(labels) + " | All shared |")
    print("|---|" + "---|" * (len(labels) + 1))
    for eng, s in summ["kernel_time_in_shared_kernels"].items():
        name = NAMES[eng].replace("*", "\\*")
        print(f"| {name} | " + " | ".join(f"{100 * s[l]:.1f}%" for l in labels) + f" | {100 * s['all_shared']:.1f}% |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/shared/bench-pareto-1204/omni")
    main(ap.parse_args().root)
