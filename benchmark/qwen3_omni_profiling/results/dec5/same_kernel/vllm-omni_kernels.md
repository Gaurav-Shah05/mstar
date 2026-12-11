# vllm-omni: top 15 GPU kernels, same-kernel arm

Config `configs/vllm-omni_samekernel_2gpu_prof.sh`, speech workload, closed loop at c=8 (the 32-request captured pass between `/start_profile` and `/stop_profile`, after a discarded pass of 32), traced with vLLM-Omni's own torch profiler, a `profiler_config` on each of its three stages (CUPTI lists the kernels inside CUDA graph replays one by one). Nsight Systems crashed its Talker stage, see METHODOLOGY.md. Share is of all GPU kernel time in the capture, on both GPUs. 328 distinct kernels, 106214.8 ms of kernel time in all.

| # | Share | Total ms | Calls | Site | Kernel |
|---|---|---|---|---|---|
| 1 | 9.8% | 10417.1 | 3087914 | other | `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<c10::BFloat16, c10::BFloat16, c1...` |
| 2 | 9.1% | 9641.8 | 555520 | MoE | `fused_moe_kernel` |
| 3 | 7.7% | 8181.2 | 3200 | convolution (Code2Wav, encoders) | `void implicit_convolve_sgemm<__nv_bfloat16, __nv_bfloat16, int, 128, 6, 7, 3, 3, 5, 1, false, false, false>(int, int, int, __nv_bfloat16 ...` |
| 4 | 4.8% | 5130.1 | 1338506 | other | `void at::native::reduce_kernel<512, 1, at::native::ReduceOp<float, at::native::MeanOps<float, float, float, float>, unsigned int, float, ...` |
| 5 | 4.0% | 4236.3 | 508650 | GEMM (cuBLAS / CUTLASS) | `nvjet_sm90_tst_64x24_64x16_4x2_h_bz_TNT` |
| 6 | 3.5% | 3693.0 | 1154368 | other | `void at::native::unrolled_elementwise_kernel<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase&)::{lambda()#3}::operator()() con...` |
| 7 | 3.1% | 3285.1 | 315300 | FlashAttention (FA2/FA3) | `void pytorch_flash::flash_fwd_kernel<Flash_fwd_kernel_traits<128, 128, 64, 4, false, false, cutlass::bfloat16_t, Flash_kernel_traits<128,...` |
| 8 | 3.0% | 3215.6 | 1279972 | other | `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<at::native::direct_copy_kernel_cuda(at::TensorIteratorBase...` |
| 9 | 3.0% | 3183.6 | 545436 | GEMM (cuBLAS / CUTLASS) | `nvjet_sm90_tst_64x8_64x16_4x1_v_bz_TNT` |
| 10 | 2.7% | 2894.7 | 1339344 | other | `void at::native::elementwise_kernel<128, 2, at::native::gpu_kernel_impl_nocast<at::native::BinaryFunctor<float, float, float, at::native:...` |
| 11 | 2.5% | 2653.7 | 277144 | FlashInfer attention | `void flashinfer::BatchPrefillWithPagedKVCacheKernel<true, flashinfer::KernelTraits<(flashinfer::MaskMode)0, 16u, 1u, 2u, 8u, 8u, 1u, 4u, ...` |
| 12 | 2.5% | 2623.4 | 672500 | other | `void at::native::elementwise_kernel<128, 4, at::native::gpu_kernel_impl_nocast<at::native::CUDAFunctor_add<c10::BFloat16> >(at::TensorIte...` |
| 13 | 2.3% | 2435.9 | 644008 | other | `void at::native::(anonymous namespace)::CatArrayBatchedCopy<at::native::(anonymous namespace)::OpaqueType<2u>, unsigned int, 4, 64, 64>(a...` |
| 14 | 2.0% | 2133.4 | 254325 | GEMM (cuBLAS / CUTLASS) | `nvjet_sm90_tst_64x136_64x8_4x1_v_bz_TNT` |
| 15 | 2.0% | 2103.8 | 1466302 | other | `void at::native::vectorized_elementwise_kernel<8, at::native::bfloat16_copy_kernel_cuda(at::TensorIteratorBase&)::{lambda(float)#1}, std:...` |

All kernels by site:

| Site | Share |
|---|---|
| other | 50.1% |
| GEMM (cuBLAS / CUTLASS) | 17.5% |
| MoE | 12.8% |
| convolution (Code2Wav, encoders) | 10.6% |
| FlashInfer attention | 3.2% |
| FlashAttention (FA2/FA3) | 3.1% |
| norm | 2.3% |
| rotary | 0.5% |
