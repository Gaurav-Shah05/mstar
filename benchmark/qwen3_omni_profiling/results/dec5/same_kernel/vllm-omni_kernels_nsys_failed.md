> Not valid. Under Nsight Systems the Talker stage died with `CUDA error: unspecified launch failure` when requests arrived, and all 96 profiling requests failed, so this window holds no serving kernels. The torch-profiler check replaces it as same_kernel/vllm-omni_kernels.md.

# vllm-omni: top 15 GPU kernels, same-kernel arm

Config `configs/vllm-omni_samekernel_2gpu.sh`, speech workload, closed loop at c=8 (the 64-request captured pass after a discarded pass of 32), traced from launch with Nsight Systems (`--cuda-graph-trace=node`, so kernels inside CUDA graphs count one by one). Share is of all GPU kernel time in the capture, on both GPUs. 83 distinct kernels, 122.3 ms of kernel time in all.

| # | Share | Total ms | Calls | Site | Kernel |
|---|---|---|---|---|---|
| 1 | 65.1% | 79.6 | 576 | MoE | `fused_moe_kernel` |
| 2 | 2.9% | 3.5 | 236 | GEMM (cuBLAS / CUTLASS) | `nvjet_sm90_tst_144x64_64x8_1x2_h_bz_bias_TNN` |
| 3 | 2.7% | 3.3 | 288 | FlashInfer attention | `void flashinfer::PrefillWithKVCacheKernel<flashinfer::SparseCollectiveMainloop<PagedParams::AdditionalParams, flashinfer::AttentionKernel...` |
| 4 | 2.7% | 3.2 | 108 | FlashAttention (FA2/FA3) | `void cutlass::device_kernel<flash::enable_sm90_or_later<flash::FlashAttnFwdSm90<flash::CollectiveMainloopFwdSm90<(int)2, cute::tuple<cute...` |
| 5 | 2.1% | 2.6 | 576 | norm | `void vllm::rms_norm_kernel<c10::BFloat16, (int)8, (int)3, (bool)1>(T1 *, const T1 *, long, long, long, long, long, const T1 *, long, floa...` |
| 6 | 2.0% | 2.4 | 192 | GEMM (cuBLAS / CUTLASS) | `nvjet_sm90_tst_128x112_64x7_4x1_v_bz_TNT` |
| 7 | 1.9% | 2.4 | 192 | GEMM (cuBLAS / CUTLASS) | `nvjet_sm90_tst_64x80_64x11_2x1_v_bz_TNT` |
| 8 | 1.7% | 2.1 | 703 | other | `void at::native::elementwise_kernel<(int)128, (int)4, void at::native::gpu_kernel_impl_nocast<at::native::direct_copy_kernel_cuda(at::Ten...` |
| 9 | 1.7% | 2.1 | 108 | GEMM (cuBLAS / CUTLASS) | `nvjet_sm90_tst_144x128_64x6_1x2_h_bz_coopA_bias_TNN` |
| 10 | 1.3% | 1.6 | 108 | GEMM (cuBLAS / CUTLASS) | `nvjet_sm90_tst_112x128_64x7_1x2_h_bz_bias_TNN` |
| 11 | 1.3% | 1.5 | 576 | norm | `std::enable_if<T2>(int)0&&vllm::_typeConvert<T1>::exists, void>::type vllm::fused_add_rms_norm_kernel<c10::BFloat16, (int)8, (bool)1>(T1 ...` |
| 12 | 1.2% | 1.4 | 108 | FlashAttention (FA2/FA3) | `void cutlass::device_kernel<flash::FlashAttnFwdCombine<cute::tuple<cute::C<(int)8>, cute::C<(int)128>>, (int)5, (int)256, (int)1, (bool)0...` |
| 13 | 1.0% | 1.3 | 302 | other | `void at::native::index_elementwise_kernel<(int)128, (int)4, void at::native::gpu_index_kernel<void at::native::index_kernel_impl<at::nati...` |
| 14 | 1.0% | 1.3 | 232 | norm | `void at::native::<unnamed>::vectorized_layer_norm_kernel<c10::BFloat16, float, (bool)0>(int, T2, const T1 *, const T1 *, const T1 *, T2 *...` |
| 15 | 1.0% | 1.2 | 288 | MoE | `void vllm::moe::topkGating<(int)8, (int)128, (int)4, (int)16, (int)32, int, __nv_bfloat16, (vllm::moe::ScoringFunc)0>(const T7 *, const b...` |

All kernels by site:

| Site | Share |
|---|---|
| MoE | 69.1% |
| GEMM (cuBLAS / CUTLASS) | 13.4% |
| other | 5.7% |
| norm | 4.4% |
| FlashAttention (FA2/FA3) | 4.0% |
| FlashInfer attention | 2.7% |
| other Triton | 0.7% |
