// Gather / scatter KV blocks for HBM-resident sets (PagedAttention-compatible).

#include "memflow/common.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

namespace memflow {

// src: [T_full, D]  indices: [K] int32  → dst: [K, D]
__global__ void gather_rows_kernel(const float* __restrict__ src,
                                   const int32_t* __restrict__ indices,
                                   float* __restrict__ dst,
                                   int K, int D) {
  int row = blockIdx.x;
  if (row >= K) return;
  int src_row = indices[row];
  const float* s = src + static_cast<int64_t>(src_row) * D;
  float* d = dst + static_cast<int64_t>(row) * D;
  for (int c = threadIdx.x; c < D; c += blockDim.x) {
    d[c] = s[c];
  }
}

torch::Tensor gather_kv_rows_cuda(const torch::Tensor& src,
                                  const torch::Tensor& indices) {
  TORCH_CHECK(src.is_cuda() && indices.is_cuda());
  TORCH_CHECK(src.dim() == 2, "src must be [T, D]");
  c10::cuda::CUDAGuard guard(src.device());
  auto s = src.contiguous().to(torch::kFloat32);
  auto idx = indices.contiguous().to(torch::kInt32);
  const int K = static_cast<int>(idx.numel());
  const int D = static_cast<int>(s.size(1));
  auto dst = torch::empty({K, D}, s.options());
  if (K == 0) return dst;
  gather_rows_kernel<<<K, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      s.data_ptr<float>(), idx.data_ptr<int32_t>(), dst.data_ptr<float>(), K, D);
  MEMFLOW_CUDA_CHECK(cudaGetLastError());
  return dst;
}

}  // namespace memflow
