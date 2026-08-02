// KV quantization-aging kernels: fp16 → int8 → int4 → int2
// q = clamp(round(x / scale), -qmax, qmax),  scale = amax(|x|) / qmax

#include "memflow/common.cuh"
#include "memflow/quantize.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

namespace memflow {
namespace {

__device__ void atomicMaxFloat(float* addr, float val) {
  int* addr_i = reinterpret_cast<int*>(addr);
  int old = *addr_i, assumed;
  do {
    assumed = old;
    old = atomicCAS(addr_i, assumed,
                    __float_as_int(fmaxf(val, __int_as_float(assumed))));
  } while (assumed != old);
}

__global__ void absmax_cas_kernel(const float* __restrict__ x, float* __restrict__ out,
                                  int64_t n) {
  float local = 0.f;
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * blockDim.x) {
    local = fmaxf(local, fabsf(x[i]));
  }
  __shared__ float smem[256];
  smem[threadIdx.x] = local;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) smem[threadIdx.x] = fmaxf(smem[threadIdx.x], smem[threadIdx.x + s]);
    __syncthreads();
  }
  if (threadIdx.x == 0) atomicMaxFloat(out, smem[0]);
}

__global__ void quantize_kernel(const float* __restrict__ x, int8_t* __restrict__ q,
                                float scale, int qmax, int64_t n) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * blockDim.x) {
    float v = nearbyintf(x[i] / scale);
    v = fminf(fmaxf(v, -static_cast<float>(qmax)), static_cast<float>(qmax));
    q[i] = static_cast<int8_t>(static_cast<int>(v));
  }
}

__global__ void dequantize_kernel(const int8_t* __restrict__ q, float* __restrict__ x,
                                  float scale, int64_t n) {
  for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * blockDim.x) {
    x[i] = static_cast<float>(q[i]) * scale;
  }
}

int qmax_for_bits(int bits) {
  TORCH_CHECK(bits == 8 || bits == 4 || bits == 2, "bits must be 8/4/2");
  return (1 << (bits - 1)) - 1;
}

torch::Tensor to_float_cuda(const torch::Tensor& t) {
  return t.contiguous().to(torch::kFloat32);
}

}  // namespace

torch::Tensor absmax_scale_cuda(const torch::Tensor& x, int bits) {
  c10::cuda::CUDAGuard guard(x.device());
  auto xf = to_float_cuda(x);
  auto out = torch::zeros({1}, xf.options());
  const int64_t n = xf.numel();
  const int threads = 256;
  const int blocks = std::min<int64_t>(1024, ceil_div(static_cast<int>(n), threads));
  absmax_cas_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
      xf.data_ptr<float>(), out.data_ptr<float>(), n);
  MEMFLOW_CUDA_CHECK(cudaGetLastError());
  const int qmax = qmax_for_bits(bits);
  float amax = out.cpu().item<float>();
  float scale = std::max(amax, 1e-8f) / static_cast<float>(qmax);
  return torch::tensor({scale}, xf.options());
}

QuantizedKV quantize_kv_cuda(const torch::Tensor& key,
                             const torch::Tensor& value,
                             int bits) {
  TORCH_CHECK(key.is_cuda() && value.is_cuda());
  c10::cuda::CUDAGuard guard(key.device());
  auto kf = to_float_cuda(key);
  auto vf = to_float_cuda(value);
  auto sk = absmax_scale_cuda(kf, bits);
  auto sv = absmax_scale_cuda(vf, bits);
  const int qmax = qmax_for_bits(bits);
  auto qk = torch::empty(kf.sizes(), kf.options().dtype(torch::kInt8));
  auto qv = torch::empty(vf.sizes(), vf.options().dtype(torch::kInt8));
  const int threads = 256;
  auto stream = at::cuda::getCurrentCUDAStream();
  {
    int64_t n = kf.numel();
    int blocks = std::min<int64_t>(1024, ceil_div(static_cast<int>(n), threads));
    quantize_kernel<<<blocks, threads, 0, stream>>>(
        kf.data_ptr<float>(), qk.data_ptr<int8_t>(), sk.item<float>(), qmax, n);
  }
  {
    int64_t n = vf.numel();
    int blocks = std::min<int64_t>(1024, ceil_div(static_cast<int>(n), threads));
    quantize_kernel<<<blocks, threads, 0, stream>>>(
        vf.data_ptr<float>(), qv.data_ptr<int8_t>(), sv.item<float>(), qmax, n);
  }
  MEMFLOW_CUDA_CHECK(cudaGetLastError());
  return QuantizedKV{qk, qv, sk, sv, bits};
}

std::tuple<torch::Tensor, torch::Tensor> dequantize_kv_cuda(
    const torch::Tensor& q_key,
    const torch::Tensor& q_value,
    const torch::Tensor& scale_k,
    const torch::Tensor& scale_v,
    int bits) {
  (void)bits;
  TORCH_CHECK(q_key.is_cuda());
  c10::cuda::CUDAGuard guard(q_key.device());
  auto k = torch::empty(q_key.sizes(), q_key.options().dtype(torch::kFloat32));
  auto v = torch::empty(q_value.sizes(), q_value.options().dtype(torch::kFloat32));
  auto stream = at::cuda::getCurrentCUDAStream();
  const int threads = 256;
  {
    int64_t n = q_key.numel();
    int blocks = std::min<int64_t>(1024, ceil_div(static_cast<int>(n), threads));
    dequantize_kernel<<<blocks, threads, 0, stream>>>(
        q_key.data_ptr<int8_t>(), k.data_ptr<float>(), scale_k.item<float>(), n);
  }
  {
    int64_t n = q_value.numel();
    int blocks = std::min<int64_t>(1024, ceil_div(static_cast<int>(n), threads));
    dequantize_kernel<<<blocks, threads, 0, stream>>>(
        q_value.data_ptr<int8_t>(), v.data_ptr<float>(), scale_v.item<float>(), n);
  }
  MEMFLOW_CUDA_CHECK(cudaGetLastError());
  return {k, v};
}

}  // namespace memflow
