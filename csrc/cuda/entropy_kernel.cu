// Fused attention-entropy aggregation kernel.
//
// E_t = H̄_t / log(t),  H̄_t = mean_{ℓ,h} [ -Σ_j α log α ]

#include "memflow/common.cuh"
#include "memflow/entropy.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <algorithm>
#include <cmath>
#include <vector>

namespace memflow {
namespace {

// One block per (layer, head); threads reduce over sequence dimension S.
template <typename T>
__global__ void entropy_per_head_kernel(
    const T* __restrict__ attn,  // [L, H, S]
    float* __restrict__ head_ent,
    int L, int H, int S) {
  const int head_idx = blockIdx.x;  // in [0, L*H)
  if (head_idx >= L * H) return;

  const T* row = attn + static_cast<int64_t>(head_idx) * S;

  // Parallel sum of -p log p
  float local = 0.f;
  for (int j = threadIdx.x; j < S; j += blockDim.x) {
    float p = static_cast<float>(row[j]);
    p = fmaxf(p, 1e-12f);
    local += -p * logf(p);
  }

  // Block reduce
  __shared__ float smem[256];
  const int tid = threadIdx.x;
  smem[tid] = local;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) smem[tid] += smem[tid + stride];
    __syncthreads();
  }
  if (tid == 0) head_ent[head_idx] = smem[0];
}

// Fused softmax + entropy from logits (numerically stable).
template <typename T>
__global__ void entropy_from_logits_kernel(
    const T* __restrict__ logits,  // [L, H, S]
    float* __restrict__ head_ent,
    int L, int H, int S) {
  const int head_idx = blockIdx.x;
  if (head_idx >= L * H) return;

  const T* row = logits + static_cast<int64_t>(head_idx) * S;

  // Pass 1: max
  float tmax = -1e30f;
  for (int j = threadIdx.x; j < S; j += blockDim.x) {
    tmax = fmaxf(tmax, static_cast<float>(row[j]));
  }
  __shared__ float smem[256];
  smem[threadIdx.x] = tmax;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) smem[threadIdx.x] = fmaxf(smem[threadIdx.x], smem[threadIdx.x + stride]);
    __syncthreads();
  }
  tmax = smem[0];
  __syncthreads();

  // Pass 2: sum exp
  float sum = 0.f;
  for (int j = threadIdx.x; j < S; j += blockDim.x) {
    sum += expf(static_cast<float>(row[j]) - tmax);
  }
  smem[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) smem[threadIdx.x] += smem[threadIdx.x + stride];
    __syncthreads();
  }
  const float Z = smem[0];
  __syncthreads();
  const float logZ = logf(fmaxf(Z, 1e-12f));

  // Pass 3: entropy = -Σ p log p = logZ - (Σ e^{x-m} (x-m)) / Z ... 
  // Actually H = -Σ p log p with p = exp(x-m)/Z
  // H = log Z - Σ p (x - m)  wait: log p = x - m - log Z
  // H = -Σ p (x - m - log Z) = -Σ p(x-m) + log Z
  float weighted = 0.f;
  for (int j = threadIdx.x; j < S; j += blockDim.x) {
    float x = static_cast<float>(row[j]) - tmax;
    float e = expf(x);
    if (e > 0.f) weighted += e * x;  // skip masked (-inf) logits
  }
  smem[threadIdx.x] = weighted;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) smem[threadIdx.x] += smem[threadIdx.x + stride];
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    float mean_x = smem[0] / fmaxf(Z, 1e-12f);
    // H = log Z - mean_x   because -Σ p(x-m-logZ) = -(mean_x) + logZ
    head_ent[head_idx] = logZ - mean_x;
  }
}

__global__ void mean_reduce_kernel(const float* head_ent, float* out, int n) {
  float sum = 0.f;
  for (int i = threadIdx.x; i < n; i += blockDim.x) sum += head_ent[i];
  __shared__ float smem[256];
  smem[threadIdx.x] = sum;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) smem[threadIdx.x] += smem[threadIdx.x + stride];
    __syncthreads();
  }
  if (threadIdx.x == 0) out[0] = smem[0] / static_cast<float>(n);
}

torch::Tensor normalize_shape(const torch::Tensor& attn) {
  // Accept [L,H,S], [B,L,H,S] (B=1), or [H,S]
  TORCH_CHECK(attn.is_cuda(), "attn_probs must be CUDA");
  TORCH_CHECK(attn.scalar_type() == torch::kFloat32 ||
                  attn.scalar_type() == torch::kFloat16 ||
                  attn.scalar_type() == torch::kBFloat16,
              "attn_probs dtype must be float32/float16/bfloat16");
  auto t = attn.contiguous();
  if (t.dim() == 4) {
    TORCH_CHECK(t.size(0) == 1, "batch > 1 not supported in entropy kernel");
    t = t.squeeze(0);
  }
  if (t.dim() == 2) {
    t = t.unsqueeze(0);  // [1, H, S]
  }
  TORCH_CHECK(t.dim() == 3, "expected [L,H,S]");
  return t;
}

float finalize_macro(const torch::Tensor& head_ent, int64_t step) {
  const int n = static_cast<int>(head_ent.numel());
  auto out = torch::empty({1}, head_ent.options().dtype(torch::kFloat32));
  mean_reduce_kernel<<<1, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      head_ent.data_ptr<float>(), out.data_ptr<float>(), n);
  MEMFLOW_CUDA_CHECK(cudaGetLastError());
  float h_bar = out.cpu().item<float>();
  const float denom = std::log(static_cast<float>(std::max<int64_t>(step, 2)));
  float e = h_bar / denom;
  if (e < 0.f) e = 0.f;
  if (e > 1.f) e = 1.f;
  return e;
}

template <typename T>
float launch_entropy(const torch::Tensor& attn, int64_t step,
                     torch::Tensor* head_out) {
  const int L = static_cast<int>(attn.size(0));
  const int H = static_cast<int>(attn.size(1));
  const int S = static_cast<int>(attn.size(2));
  auto head_ent = torch::empty({L, H}, attn.options().dtype(torch::kFloat32));
  const int blocks = L * H;
  const int threads = 256;
  auto stream = at::cuda::getCurrentCUDAStream();
  entropy_per_head_kernel<T><<<blocks, threads, 0, stream>>>(
      attn.data_ptr<T>(), head_ent.data_ptr<float>(), L, H, S);
  MEMFLOW_CUDA_CHECK(cudaGetLastError());
  if (head_out) *head_out = head_ent;
  return finalize_macro(head_ent, step);
}

template <typename T>
float launch_entropy_logits(const torch::Tensor& logits, int64_t step) {
  const int L = static_cast<int>(logits.size(0));
  const int H = static_cast<int>(logits.size(1));
  const int S = static_cast<int>(logits.size(2));
  auto head_ent = torch::empty({L, H}, logits.options().dtype(torch::kFloat32));
  entropy_from_logits_kernel<T><<<L * H, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      logits.data_ptr<T>(), head_ent.data_ptr<float>(), L, H, S);
  MEMFLOW_CUDA_CHECK(cudaGetLastError());
  return finalize_macro(head_ent, step);
}

// Reduce per-head entropies to E_t on device (no host sync).
template <typename T>
torch::Tensor launch_entropy_device(const torch::Tensor& attn, int64_t step) {
  const int L = static_cast<int>(attn.size(0));
  const int H = static_cast<int>(attn.size(1));
  const int S = static_cast<int>(attn.size(2));
  auto head_ent = torch::empty({L, H}, attn.options().dtype(torch::kFloat32));
  auto stream = at::cuda::getCurrentCUDAStream();
  entropy_per_head_kernel<T><<<L * H, 256, 0, stream>>>(
      attn.data_ptr<T>(), head_ent.data_ptr<float>(), L, H, S);
  MEMFLOW_CUDA_CHECK(cudaGetLastError());
  auto mean = torch::empty({1}, head_ent.options());
  mean_reduce_kernel<<<1, 256, 0, stream>>>(
      head_ent.data_ptr<float>(), mean.data_ptr<float>(), L * H);
  MEMFLOW_CUDA_CHECK(cudaGetLastError());
  const double denom = std::log(static_cast<double>(std::max<int64_t>(step, 2)));
  return (mean / denom).clamp_(0.0, 1.0).contiguous();
}

}  // namespace

float attention_entropy_cuda(const torch::Tensor& attn_probs, int64_t step) {
  c10::cuda::CUDAGuard guard(attn_probs.device());
  auto attn = normalize_shape(attn_probs);
  if (attn.scalar_type() == torch::kFloat32) {
    return launch_entropy<float>(attn, step, nullptr);
  }
  if (attn.scalar_type() == torch::kFloat16) {
    return launch_entropy<at::Half>(attn, step, nullptr);
  }
  // bfloat16
  return launch_entropy<at::BFloat16>(attn, step, nullptr);
}

float attention_entropy_with_heads_cuda(const torch::Tensor& attn_probs,
                                        int64_t step,
                                        torch::Tensor& head_entropies) {
  c10::cuda::CUDAGuard guard(attn_probs.device());
  auto attn = normalize_shape(attn_probs);
  float e;
  if (attn.scalar_type() == torch::kFloat32) {
    e = launch_entropy<float>(attn, step, &head_entropies);
  } else if (attn.scalar_type() == torch::kFloat16) {
    e = launch_entropy<at::Half>(attn, step, &head_entropies);
  } else {
    e = launch_entropy<at::BFloat16>(attn, step, &head_entropies);
  }
  return e;
}

float attention_entropy_from_logits_cuda(const torch::Tensor& logits,
                                         int64_t step) {
  c10::cuda::CUDAGuard guard(logits.device());
  auto t = normalize_shape(logits);
  if (t.scalar_type() == torch::kFloat32) {
    return launch_entropy_logits<float>(t, step);
  }
  if (t.scalar_type() == torch::kFloat16) {
    return launch_entropy_logits<at::Half>(t, step);
  }
  return launch_entropy_logits<at::BFloat16>(t, step);
}

torch::Tensor attention_entropy_device_cuda(const torch::Tensor& attn_probs,
                                            int64_t step) {
  c10::cuda::CUDAGuard guard(attn_probs.device());
  auto attn = normalize_shape(attn_probs);
  if (attn.scalar_type() == torch::kFloat32) {
    return launch_entropy_device<float>(attn, step);
  }
  if (attn.scalar_type() == torch::kFloat16) {
    return launch_entropy_device<at::Half>(attn, step);
  }
  return launch_entropy_device<at::BFloat16>(attn, step);
}

// attention_entropy_cpu is defined in csrc/cpp/entropy_cpu.cpp

}  // namespace memflow
