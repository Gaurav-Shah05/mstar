# vllm: top 15 GPU kernels, same-kernel arm

Config `configs/vllm_samekernel_2gpu.sh`, text workload, closed loop at c=8 (the 64-request captured pass after a discarded pass of 32), traced from launch with Nsight Systems (`--cuda-graph-trace=node`, so kernels inside CUDA graphs count one by one). Share is of all GPU kernel time in the capture, on both GPUs. 143 distinct kernels, 28810.6 ms of kernel time in all.

| # | Share | Total ms | Calls | Site | Kernel |
|---|---|---|---|---|---|
| 1 | 39.7% | 11439.9 | 445824 | MoE | `fused_moe_kernel` |
| 2 | 8.9% | 2562.1 | 442176 | GEMM (cuBLAS / CUTLASS) | `nvjet_sm90_tst_64x8_64x16_4x1_v_bz_TNT` |
| 3 | 7.8% | 2253.2 | 222048 | FlashInfer attention | `void flashinfer::BatchPrefillWithPagedKVCacheKernel<(bool)1, flashinfer::KernelTraits<(flashinfer::MaskMode)0, (unsigned int)16, (unsigne...` |
| 4 | 6.7% | 1923.7 | 447958 | FlashInfer attention | `void flashinfer::trtllm_mnnvl_allreduce::oneshotAllreduceFusionKernel<(unsigned char)2, __nv_bfloat16, (bool)0, (flashinfer::trtllm_mnnvl...` |
| 5 | 4.1% | 1169.8 | 220320 | GEMM (cuBLAS / CUTLASS) | `nvjet_sm90_tst_8x64_64x16_4x1_v_bz_TNN` |
| 6 | 3.6% | 1032.4 | 445824 | norm | `std::enable_if<T2>(int)0&&vllm::_typeConvert<T1>::exists, void>::type vllm::fused_add_rms_norm_kernel<c10::BFloat16, (int)8, (bool)1>(T1 ...` |
| 7 | 3.2% | 915.0 | 451008 | other | `void at::native::elementwise_kernel<(int)128, (int)4, void at::native::gpu_kernel_impl_nocast<at::native::direct_copy_kernel_cuda(at::Ten...` |
| 8 | 3.1% | 902.9 | 222912 | MoE | `void vllm::moe::topkGating<(int)8, (int)128, (int)4, (int)16, (int)32, int, __nv_bfloat16, (vllm::moe::ScoringFunc)0>(const T7 *, const b...` |
| 9 | 3.1% | 898.0 | 445824 | norm | `void vllm::rms_norm_kernel<c10::BFloat16, (int)8, (int)3, (bool)1>(T1 *, const T1 *, long, long, long, long, long, const T1 *, long, floa...` |
| 10 | 3.0% | 875.8 | 222962 | other | `void at::native::index_elementwise_kernel<(int)128, (int)4, void at::native::gpu_index_kernel<void at::native::index_kernel_impl<at::nati...` |
| 11 | 2.2% | 643.8 | 222144 | MoE | `void vllm::moe::moe_align_block_size_kernel<int>(const T1 *, int *, int *, int *, int *, int, int, int, int, unsigned long, int *, int, i...` |
| 12 | 1.9% | 539.6 | 222048 | FlashInfer attention | `void flashinfer::PersistentVariableLengthMergeStatesKernel<(unsigned int)8, (unsigned int)16, (unsigned int)8, (unsigned int)4, __nv_bflo...` |
| 13 | 1.8% | 523.2 | 2612 | FlashInfer attention | `void flashinfer::trtllm_mnnvl_allreduce::twoshotAllreduceKernel<(unsigned char)2, __nv_bfloat16, (bool)1, float4>(flashinfer::trtllm_mnnv...` |
| 14 | 1.6% | 466.9 | 222912 | other | `void vllm::reshape_and_cache_flash_kernel<__nv_bfloat16, __nv_bfloat16, (vllm::Fp8KVCacheDataType)0>(const T1 *, const T1 *, T2 *, T2 *, ...` |
| 15 | 1.6% | 455.9 | 222912 | rotary | `_triton_mrope_forward` |

All kernels by site:

| Site | Share |
|---|---|
| MoE | 49.0% |
| FlashInfer attention | 18.3% |
| GEMM (cuBLAS / CUTLASS) | 14.5% |
| other | 8.9% |
| norm | 6.8% |
| rotary | 1.7% |
| communication | 0.8% |
| FlashAttention (FA2/FA3) | 0.1% |
