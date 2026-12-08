# sglang: top 15 GPU kernels, same-kernel arm

Config `configs/sglang_samekernel_2gpu.sh`, text workload, closed loop at c=8 (the 64-request captured pass after a discarded pass of 32), traced from launch with Nsight Systems (`--cuda-graph-trace=node`, so kernels inside CUDA graphs count one by one). Share is of all GPU kernel time in the capture, on both GPUs. 168 distinct kernels, 34412.6 ms of kernel time in all.

| # | Share | Total ms | Calls | Site | Kernel |
|---|---|---|---|---|---|
| 1 | 32.9% | 11337.4 | 444096 | MoE | `fused_moe_kernel` |
| 2 | 19.9% | 6842.2 | 222048 | MoE | `void sglang::act_and_mul_kernel<__nv_bfloat16, (sglang::ActivationKind)0, (bool)1, (bool)1, (bool)0, (bool)0, (bool)0, (bool)0, (bool)0>(...` |
| 3 | 7.4% | 2555.7 | 442560 | GEMM (cuBLAS / CUTLASS) | `nvjet_sm90_tst_64x8_64x16_4x1_v_bz_TNT` |
| 4 | 7.2% | 2467.3 | 449658 | communication | `void sglang::all_reduce_1shot_push_kernel<__nv_bfloat16, (unsigned int)2, (bool)1>(sglang::AllReducePushParams<T2>)` |
| 5 | 6.8% | 2344.6 | 220320 | FlashInfer attention | `void flashinfer::BatchPrefillWithPagedKVCacheKernel<(bool)1, flashinfer::KernelTraits<(flashinfer::MaskMode)0, (unsigned int)16, (unsigne...` |
| 6 | 5.3% | 1813.2 | 444096 | norm | `kernel_cutlass_kernel_flashinfernormkernelsfused_add_rmsnormFusedAddRMSNormKernel_object_at__tensorptrbf16gmemalign128oi64204820481_tenso...` |
| 7 | 4.6% | 1594.7 | 221280 | MoE | `_moe_sum_reduce_kernel` |
| 8 | 3.4% | 1158.4 | 220320 | GEMM (cuBLAS / CUTLASS) | `nvjet_sm90_tst_8x64_64x16_4x1_v_bz_TNN` |
| 9 | 2.4% | 831.7 | 221280 | MoE | `_moe_align_small_numel_kernel` |
| 10 | 1.6% | 552.1 | 221664 | FlashInfer attention | `void flashinfer::PersistentVariableLengthMergeStatesKernel<(unsigned int)8, (unsigned int)16, (unsigned int)8, (unsigned int)4, __nv_bflo...` |
| 11 | 1.5% | 527.4 | 221576 | other | `void at::native::elementwise_kernel<(int)128, (int)4, void at::native::gpu_kernel_impl_nocast<at::native::direct_copy_kernel_cuda(at::Ten...` |
| 12 | 1.5% | 518.5 | 222048 | rotary | `_triton_mrope_forward_fused` |
| 13 | 1.3% | 431.6 | 222048 | other | `void sglang::moe::route_warp::route_warp_kernel<(unsigned int)128, (unsigned int)8, (unsigned int)1, (unsigned int)1, (sglang::moe::route...` |
| 14 | 1.0% | 347.1 | 4626 | GEMM (cuBLAS / CUTLASS) | `nvjet_sm90_tst_192x8_64x8_2x1_v_bz_TNT` |
| 15 | 0.9% | 319.9 | 222048 | norm | `void sglang::fused_qknorm_half_warp<(bool)1, __nv_bfloat16>(sglang::QKNormParams)` |

All kernels by site:

| Site | Share |
|---|---|
| MoE | 59.9% |
| GEMM (cuBLAS / CUTLASS) | 12.0% |
| FlashInfer attention | 8.5% |
| communication | 7.2% |
| norm | 6.3% |
| other | 4.4% |
| rotary | 1.5% |
| FlashAttention (FA2/FA3) | 0.1% |
| other Triton | 0.0% |
