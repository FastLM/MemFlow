// Device-side PCRP kernels (see csrc/include/memflow/pcrp_gpu.h).

#include "memflow/common.cuh"
#include "memflow/pcrp_gpu.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cmath>

namespace memflow {
namespace {

constexpr int kTierHbmFp16 = 0;
constexpr int kTierCpuInt8 = 1;
constexpr int kTierNvmeInt4 = 2;
constexpr int kTierNvmeInt2 = 3;
constexpr int kTierEvicted = 4;
constexpr int kTierCpuInt4 = 5;

__device__ inline bool on_cpu(int t) {
  return t == kTierCpuInt8 || t == kTierCpuInt4;
}
__device__ inline bool on_nvme(int t) {
  return t == kTierNvmeInt4 || t == kTierNvmeInt2;
}

__global__ void pcrp_observe_kernel(
    const float* __restrict__ mass,
    float* __restrict__ cum_attn,
    int* __restrict__ last_hit,
    int step,
    int n) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= n) return;
  const float m = mass[j];
  cum_attn[j] += m;
  // Refresh τ_j only on above-uniform mass (softmax is strictly positive,
  // so a mass>0 test would refresh every token every step).
  if (m > 1.0f / static_cast<float>(n)) {
    last_hit[j] = step;
  }
}

__global__ void pcrp_score_kernel(
    const float* __restrict__ cum_attn,
    const int* __restrict__ last_hit,
    const int* __restrict__ tier,
    const uint8_t* __restrict__ is_sink,
    const float* __restrict__ phase_dev,
    const float* __restrict__ mu_tab,
    float gamma,
    float sigma,
    int t,
    int obs,
    int n,
    float recency_scale,
    float* __restrict__ scores) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= n) return;
  if (tier[j] == kTierEvicted) {
    scores[j] = -1e30f;
    return;
  }
  int phase = static_cast<int>(phase_dev[0]);
  phase = min(max(phase, 1), 3);
  const float mu = mu_tab[phase - 1];
  // obs<=1: caller already stored an EMA / normalized history mass.
  const float a_bar = (obs <= 1)
      ? cum_attn[j]
      : cum_attn[j] / static_cast<float>(max(obs, 1));
  const float r = expf(-gamma * static_cast<float>(max(t - last_hit[j], 0)));
  const float sink = is_sink[j] ? sigma : 0.f;
  // recency_scale puts r on the same total mass as the history feature.
  scores[j] = mu * a_bar + (1.f - mu) * r * recency_scale + sink;
}

__global__ void pcrp_age_kernel(
    const int64_t* __restrict__ order,
    const int* __restrict__ k_max_dev,
    int* __restrict__ tier,
    int* __restrict__ tier_enter,
    const float* __restrict__ phase_dev,
    int step,
    const int* __restrict__ hbm_to_cpu_tab,
    const int* __restrict__ cpu_to_nvme_tab,
    const int* __restrict__ age_limit_tab,
    int cpu_dwell,
    int n) {
  const int pos = blockIdx.x * blockDim.x + threadIdx.x;
  if (pos >= n) return;
  const int j = static_cast<int>(order[pos]);
  if (tier[j] == kTierEvicted) return;
  const int k_max = k_max_dev[0];
  if (pos < k_max) {
    // Kept: (re-)promote to HBM fp16.
    if (tier[j] != kTierHbmFp16) {
      tier[j] = kTierHbmFp16;
      tier_enter[j] = step;
    }
    return;
  }
  int phase = static_cast<int>(phase_dev[0]);
  phase = min(max(phase, 1), 3);
  const int hbm_to_cpu = hbm_to_cpu_tab[phase - 1];
  const int cpu_to_nvme = cpu_to_nvme_tab[phase - 1];
  const int age_limit = age_limit_tab[phase - 1];
  const int cur = tier[j];
  const int age = step - tier_enter[j];
  if (cur == kTierHbmFp16) {
    tier[j] = hbm_to_cpu;
    tier_enter[j] = step;
  } else if (on_cpu(cur)) {
    if (age >= cpu_dwell) {
      tier[j] = cpu_to_nvme;
      tier_enter[j] = step;
    } else if (cur == kTierCpuInt8 && hbm_to_cpu == kTierCpuInt4) {
      tier[j] = kTierCpuInt4;
    }
  } else if (on_nvme(cur)) {
    if (age > age_limit) {
      tier[j] = kTierEvicted;
    } else if (cur == kTierNvmeInt4 && cpu_to_nvme == kTierNvmeInt2) {
      tier[j] = kTierNvmeInt2;
    }
  }
}

}  // namespace

void pcrp_observe_cuda(torch::Tensor mass,
                       torch::Tensor cum_attn,
                       torch::Tensor last_hit,
                       int64_t step) {
  c10::cuda::CUDAGuard guard(mass.device());
  TORCH_CHECK(mass.is_cuda() && cum_attn.is_cuda() && last_hit.is_cuda(),
              "tensors must be CUDA");
  TORCH_CHECK(mass.scalar_type() == torch::kFloat32 && mass.is_contiguous(),
              "mass must be contiguous float32");
  TORCH_CHECK(cum_attn.scalar_type() == torch::kFloat32 &&
                  cum_attn.is_contiguous(),
              "cum_attn must be contiguous float32");
  TORCH_CHECK(last_hit.scalar_type() == torch::kInt && last_hit.is_contiguous(),
              "last_hit must be contiguous int32");
  const int n = static_cast<int>(mass.numel());
  TORCH_CHECK(cum_attn.numel() == n && last_hit.numel() == n,
              "shape mismatch");
  if (n == 0) return;
  auto stream = at::cuda::getCurrentCUDAStream();
  pcrp_observe_kernel<<<ceil_div(n, 256), 256, 0, stream>>>(
      mass.data_ptr<float>(), cum_attn.data_ptr<float>(),
      last_hit.data_ptr<int>(), static_cast<int>(step), n);
  MEMFLOW_CUDA_CHECK(cudaGetLastError());
}

torch::Tensor pcrp_score_cuda(torch::Tensor cum_attn,
                              torch::Tensor last_hit,
                              torch::Tensor tier,
                              torch::Tensor is_sink,
                              torch::Tensor phase_dev,
                              torch::Tensor mu_tab,
                              double recency_gamma,
                              double sink_bonus,
                              int64_t step,
                              int64_t obs_steps,
                              double recency_scale) {
  c10::cuda::CUDAGuard guard(cum_attn.device());
  const int n = static_cast<int>(cum_attn.numel());
  TORCH_CHECK(cum_attn.is_cuda() && cum_attn.scalar_type() == torch::kFloat32,
              "cum_attn must be CUDA float32");
  TORCH_CHECK(last_hit.scalar_type() == torch::kInt, "last_hit must be int32");
  TORCH_CHECK(tier.scalar_type() == torch::kInt, "tier must be int32");
  TORCH_CHECK(mu_tab.is_cuda() && mu_tab.numel() == 3, "mu_tab must be [3]");
  TORCH_CHECK(phase_dev.is_cuda() && phase_dev.numel() == 1,
              "phase_dev must be a device scalar");
  auto phase_f = phase_dev.to(torch::kFloat32).contiguous();
  auto sink_u8 = is_sink.to(torch::kUInt8).contiguous();
  auto scores = torch::empty({n}, cum_attn.options());
  if (n == 0) return scores;
  auto stream = at::cuda::getCurrentCUDAStream();
  pcrp_score_kernel<<<ceil_div(n, 256), 256, 0, stream>>>(
      cum_attn.data_ptr<float>(), last_hit.data_ptr<int>(),
      tier.data_ptr<int>(), sink_u8.data_ptr<uint8_t>(),
      phase_f.data_ptr<float>(), mu_tab.data_ptr<float>(),
      static_cast<float>(recency_gamma), static_cast<float>(sink_bonus),
      static_cast<int>(step),
      static_cast<int>(obs_steps > 0 ? obs_steps : step), n,
      static_cast<float>(recency_scale),
      scores.data_ptr<float>());
  MEMFLOW_CUDA_CHECK(cudaGetLastError());
  return scores;
}

void pcrp_age_cuda(torch::Tensor order,
                   torch::Tensor k_max_dev,
                   torch::Tensor tier,
                   torch::Tensor tier_enter,
                   torch::Tensor phase_dev,
                   int64_t step,
                   torch::Tensor hbm_to_cpu_tab,
                   torch::Tensor cpu_to_nvme_tab,
                   torch::Tensor age_limit_tab,
                   int64_t cpu_dwell) {
  c10::cuda::CUDAGuard guard(order.device());
  const int n = static_cast<int>(order.numel());
  TORCH_CHECK(order.scalar_type() == torch::kLong, "order must be int64");
  TORCH_CHECK(tier.scalar_type() == torch::kInt, "tier must be int32");
  TORCH_CHECK(tier_enter.scalar_type() == torch::kInt,
              "tier_enter must be int32");
  auto kmax_i = k_max_dev.to(torch::kInt).contiguous();
  TORCH_CHECK(kmax_i.is_cuda() && kmax_i.numel() == 1,
              "k_max_dev must be a device scalar");
  auto phase_f = phase_dev.to(torch::kFloat32).contiguous();
  TORCH_CHECK(phase_f.is_cuda() && phase_f.numel() == 1,
              "phase_dev must be a device scalar");
  auto h2c = hbm_to_cpu_tab.to(torch::kInt).contiguous();
  auto c2n = cpu_to_nvme_tab.to(torch::kInt).contiguous();
  auto alim = age_limit_tab.to(torch::kInt).contiguous();
  TORCH_CHECK(h2c.is_cuda() && h2c.numel() == 3 && c2n.numel() == 3 &&
                  alim.numel() == 3,
              "rule tables must be CUDA int32[3]");
  if (n == 0) return;
  auto stream = at::cuda::getCurrentCUDAStream();
  pcrp_age_kernel<<<ceil_div(n, 256), 256, 0, stream>>>(
      order.data_ptr<int64_t>(), kmax_i.data_ptr<int>(),
      tier.data_ptr<int>(), tier_enter.data_ptr<int>(),
      phase_f.data_ptr<float>(), static_cast<int>(step),
      h2c.data_ptr<int>(), c2n.data_ptr<int>(), alim.data_ptr<int>(),
      static_cast<int>(cpu_dwell), n);
  MEMFLOW_CUDA_CHECK(cudaGetLastError());
}

}  // namespace memflow
