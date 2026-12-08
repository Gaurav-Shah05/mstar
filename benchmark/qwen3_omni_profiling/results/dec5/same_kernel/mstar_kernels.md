# mstar: top 15 GPU kernels, same-kernel arm

Config `configs/mstar_samekernel_2gpu.sh`, speech workload, closed loop at c=8 (the 64-request captured pass after a discarded pass of 32), traced from launch with Nsight Systems (`--cuda-graph-trace=node`, so kernels inside CUDA graphs count one by one). Share is of all GPU kernel time in the capture, on both GPUs. 262 distinct kernels, 71745.0 ms of kernel time in all.

| # | Share | Total ms | Calls | Site | Kernel |
|---|---|---|---|---|---|
| 1 | 24.8% | 17812.1 | 903096 | MoE | `fused_moe_kernel` |
| 2 | 19.6% | 14088.0 | 2400275 | other | `_cp_linear_kernel` |
| 3 | 6.7% | 4779.4 | 845597 | GEMM (cuBLAS / CUTLASS) | `nvjet_tst_64x8_64x16_4x1_v_bz_TNT` |
| 4 | 6.0% | 4298.0 | 445852 | FlashInfer attention | `void flashinfer::BatchPrefillWithPagedKVCacheKernel<(bool)1, flashinfer::KernelTraits<(flashinfer::MaskMode)0, (unsigned int)16, (unsigne...` |
| 5 | 3.5% | 2534.0 | 397156 | other | `void at::native::elementwise_kernel<(int)128, (int)4, void at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<c10::BFloat16, c1...` |
| 6 | 3.0% | 2174.2 | 303792 | GEMM (cuBLAS / CUTLASS) | `nvjet_tst_64x8_64x16_4x1_v_bz_splitK_TNT` |
| 7 | 2.6% | 1849.9 | 573200 | other | `_cp_attend_kernel` |
| 8 | 2.5% | 1760.7 | 447092 | MoE | `_route_align_kernel` |
| 9 | 2.3% | 1671.5 | 114640 | other | `_fused_sample_kernel` |
| 10 | 2.0% | 1400.8 | 282960 | GEMM (cuBLAS / CUTLASS) | `nvjet_tst_64x8_64x16_2x1_v_bz_TNT` |
| 11 | 1.9% | 1375.1 | 613536 | norm | `kernel_cutlass_kernel_flashinfernormkernelsfused_add_rmsnormFusedAddRMSNormKernel_object_at__tensorptrbf16gmemalign128oi64204820481_tenso...` |
| 12 | 1.5% | 1088.2 | 144780 | rotary | `void flashinfer::BatchQKApplyRotaryPosIdsKernel<(bool)0, (unsigned int)128, (unsigned int)8, (unsigned int)16, __nv_bfloat16, long>(T5 *,...` |
| 13 | 1.5% | 1086.1 | 445852 | FlashInfer attention | `void flashinfer::PersistentVariableLengthMergeStatesKernel<(unsigned int)8, (unsigned int)16, (unsigned int)8, (unsigned int)4, __nv_bflo...` |
| 14 | 1.4% | 1010.0 | 309774 | other | `void at::native::elementwise_kernel<(int)128, (int)4, void at::native::gpu_kernel_impl_nocast<at::native::direct_copy_kernel_cuda(at::Ten...` |
| 15 | 1.3% | 943.8 | 6391 | GEMM (cuBLAS / CUTLASS) | `nvjet_tst_384x8_64x4_2x1_v_bz_TNT` |

All kernels by site:

| Site | Share |
|---|---|
| other | 35.7% |
| MoE | 29.5% |
| GEMM (cuBLAS / CUTLASS) | 17.2% |
| FlashInfer attention | 7.6% |
| convolution (Code2Wav, encoders) | 4.3% |
| norm | 3.3% |
| rotary | 1.6% |
| norm + rotary (fused) | 0.8% |
| FlashAttention (FA2/FA3) | 0.1% |
