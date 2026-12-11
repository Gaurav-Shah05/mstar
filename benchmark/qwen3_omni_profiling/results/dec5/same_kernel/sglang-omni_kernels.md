# sglang-omni: top 15 GPU kernels, same-kernel arm

Config `configs/sglang-omni_samekernel_2gpu.sh`, speech workload, closed loop at c=8 (the 64-request captured pass after a discarded pass of 32), traced from launch with Nsight Systems (`--cuda-graph-trace=node`, so kernels inside CUDA graphs count one by one). Share is of all GPU kernel time in the capture, on both GPUs. 343 distinct kernels, 78971.3 ms of kernel time in all.

| # | Share | Total ms | Calls | Site | Kernel |
|---|---|---|---|---|---|
| 1 | 20.9% | 16486.3 | 786824 | MoE | `fused_moe_kernel` |
| 2 | 11.1% | 8798.1 | 568784 | MoE | `void sglang::act_and_mul_kernel<__nv_bfloat16, (sglang::ActivationKind)0, (bool)1, (bool)0, (bool)0, (bool)0, (bool)0, (bool)0>(sglang::A...` |
| 3 | 7.7% | 6089.7 | 1089750 | GEMM (cuBLAS / CUTLASS) | `gemv_add_kernel` |
| 4 | 6.5% | 5117.8 | 544875 | norm + rotary (fused) | `norm_qkv_rope_store_kernel` |
| 5 | 6.2% | 4913.0 | 897288 | GEMM (cuBLAS / CUTLASS) | `nvjet_sm90_tst_64x8_64x16_4x1_v_bz_TNT` |
| 6 | 5.9% | 4620.1 | 390896 | MoE | `_moe_sum_reduce_kernel` |
| 7 | 5.4% | 4273.1 | 544875 | norm | `norm_gate_up_silu_kernel` |
| 8 | 5.1% | 4059.7 | 389264 | FlashInfer attention | `void flashinfer::BatchPrefillWithPagedKVCacheKernel<(bool)1, flashinfer::KernelTraits<(flashinfer::MaskMode)0, (unsigned int)16, (unsigne...` |
| 9 | 4.3% | 3375.2 | 544875 | other | `decode_attention_kernel` |
| 10 | 2.3% | 1854.6 | 250152 | GEMM (cuBLAS / CUTLASS) | `nvjet_sm90_tst_64x8_64x16_4x1_v_bz_splitK_TNT` |
| 11 | 1.7% | 1327.8 | 496224 | norm | `kernel_cutlass_kernel_flashinfernormkernelsfused_add_rmsnormFusedAddRMSNormKernel_object_at__tensorptrbf16gmemalign128oi64204820481_tenso...` |
| 12 | 1.5% | 1159.0 | 393412 | other Triton | `_router_triton_kernel` |
| 13 | 1.4% | 1139.5 | 204240 | GEMM (cuBLAS / CUTLASS) | `nvjet_sm90_tst_64x8_64x16_2x1_v_bz_TNT` |
| 14 | 1.4% | 1070.2 | 390896 | MoE | `_moe_align_small_numel_kernel` |
| 15 | 1.3% | 1036.5 | 393344 | FlashInfer attention | `void flashinfer::PersistentVariableLengthMergeStatesKernel<(unsigned int)8, (unsigned int)16, (unsigned int)8, (unsigned int)4, __nv_bflo...` |

All kernels by site:

| Site | Share |
|---|---|
| MoE | 39.3% |
| GEMM (cuBLAS / CUTLASS) | 23.2% |
| other | 10.7% |
| norm | 9.1% |
| FlashInfer attention | 6.5% |
| norm + rotary (fused) | 6.5% |
| convolution (Code2Wav, encoders) | 1.6% |
| other Triton | 1.5% |
| rotary | 1.3% |
| FlashAttention (FA2/FA3) | 0.4% |
