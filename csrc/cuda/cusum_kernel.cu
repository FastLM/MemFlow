// Device-side AEPD CUSUM kernel (see csrc/include/memflow/cusum_gpu.h).
//
// One block / one thread per decode step: the controller is O(1) scalar work
// plus an O(min(count, var_window)) pass for the PPM σ² feature, all on
// device. Mirrors csrc/cpp/aepd.cpp semantics exactly.

#include "memflow/common.cuh"
#include "memflow/cusum_gpu.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cmath>

namespace memflow {
namespace {

__global__ void aepd_update_kernel(
    const float* __restrict__ e_t_ptr,
    float* __restrict__ state,
    int window,
    float kappa,
    float delta0,
    float beta,
    int max_transitions,
    int var_window) {
  // Single-thread controller update.
  if (threadIdx.x != 0 || blockIdx.x != 0) return;

  float e_t = fminf(fmaxf(e_t_ptr[0], 0.f), 1.f);
  float* ring = state + AEPD_STATE_HEADER;

  const float count = state[AEPD_IDX_COUNT];
  state[AEPD_IDX_FIRED] = 0.f;
  state[AEPD_IDX_E_RAW] = e_t;

  if (count < 0.5f) {
    // First sample: initialize EMA, no fire.
    state[AEPD_IDX_EMA] = e_t;
    state[AEPD_IDX_PREV_EMA] = e_t;
    ring[0] = e_t;
    state[AEPD_IDX_RING_SUM] = e_t;
    state[AEPD_IDX_COUNT] = 1.f;
    state[AEPD_IDX_HEAD] = (window > 1) ? 1.f : 0.f;
    state[AEPD_IDX_DELTA_EMA] = 0.f;
    state[AEPD_IDX_SIGMA2] = 0.f;
    return;
  }

  // Ê_t = β Ê_{t-1} + (1-β) E_t
  const float ema_prev = state[AEPD_IDX_EMA];
  const float ema = beta * ema_prev + (1.f - beta) * e_t;
  state[AEPD_IDX_PREV_EMA] = ema_prev;
  state[AEPD_IDX_EMA] = ema;

  // Ring push (trailing mean window).
  int head = static_cast<int>(state[AEPD_IDX_HEAD]);
  float ring_sum = state[AEPD_IDX_RING_SUM];
  float cnt = count;
  if (static_cast<int>(cnt) < window) {
    ring[head] = ema;
    ring_sum += ema;
    head = (head + 1) % window;
    cnt += 1.f;
  } else {
    ring_sum += ema - ring[head];
    ring[head] = ema;
    head = (head + 1) % window;
  }
  state[AEPD_IDX_HEAD] = static_cast<float>(head);
  state[AEPD_IDX_RING_SUM] = ring_sum;
  state[AEPD_IDX_COUNT] = cnt;

  // z_t = Ê_t - μ̂_t (μ̂ over trailing window)
  const float mu_hat = ring_sum / cnt;
  const float z = ema - mu_hat;

  // S⁺/S⁻ with leak β; one-sided g on |ΔÊ|
  float s_plus = fmaxf(0.f, beta * state[AEPD_IDX_S_PLUS] + (z - delta0));
  float s_minus = fmaxf(0.f, beta * state[AEPD_IDX_S_MINUS] - (z + delta0));
  const float delta_ema = fabsf(ema - ema_prev);
  float g = fmaxf(0.f, state[AEPD_IDX_G] + delta_ema - delta0);
  state[AEPD_IDX_DELTA_EMA] = delta_ema;

  const float score = fmaxf(fmaxf(s_plus, s_minus), g);
  int transitions = static_cast<int>(state[AEPD_IDX_TRANSITIONS]);
  if (score > kappa && transitions < max_transitions) {
    int phase = static_cast<int>(state[AEPD_IDX_PHASE]);
    if (phase == 1) {
      phase = 2;  // I → II
    } else if (phase == 2) {
      phase = 3;  // II → III
    }
    state[AEPD_IDX_PHASE] = static_cast<float>(phase);
    state[AEPD_IDX_TRANSITIONS] = static_cast<float>(transitions + 1);
    s_plus = s_minus = g = 0.f;
    state[AEPD_IDX_FIRED] = 1.f;
  }
  state[AEPD_IDX_S_PLUS] = s_plus;
  state[AEPD_IDX_S_MINUS] = s_minus;
  state[AEPD_IDX_G] = g;

  // σ² over the last min(count, var_window) ring entries (PPM feature).
  const int n = static_cast<int>(cnt);
  const int vw = min(min(n, var_window), window);
  if (vw > 1) {
    // Entries from oldest to newest starting at (head - n) mod window; the
    // variance is order-independent, so walk the vw slots ending at head-1.
    float mean = 0.f;
    for (int i = 0; i < vw; ++i) {
      int idx = (head - 1 - i + 2 * window) % window;
      mean += ring[idx];
    }
    mean /= static_cast<float>(vw);
    float acc = 0.f;
    for (int i = 0; i < vw; ++i) {
      int idx = (head - 1 - i + 2 * window) % window;
      const float d = ring[idx] - mean;
      acc += d * d;
    }
    state[AEPD_IDX_SIGMA2] = acc / static_cast<float>(vw);
  } else {
    state[AEPD_IDX_SIGMA2] = 0.f;
  }
}

}  // namespace

torch::Tensor aepd_state_new_cuda(int64_t window, torch::Device device) {
  TORCH_CHECK(window > 0, "window must be positive");
  auto state = torch::zeros({AEPD_STATE_HEADER + window},
                            torch::TensorOptions()
                                .dtype(torch::kFloat32)
                                .device(device));
  // phase starts at CONTEXT_SCAN (1)
  state.index_put_({AEPD_IDX_PHASE}, 1.0f);
  return state;
}

void aepd_update_cuda(torch::Tensor e_t,
                      torch::Tensor state,
                      int64_t step,
                      double kappa,
                      double delta0,
                      double beta,
                      int64_t max_transitions,
                      int64_t sigma2_var_window) {
  c10::cuda::CUDAGuard guard(state.device());
  TORCH_CHECK(e_t.is_cuda() && state.is_cuda(), "e_t/state must be CUDA");
  TORCH_CHECK(e_t.scalar_type() == torch::kFloat32 && e_t.numel() == 1,
              "e_t must be a float32 device scalar");
  TORCH_CHECK(state.scalar_type() == torch::kFloat32 && state.is_contiguous(),
              "state must be contiguous float32");
  const int window = static_cast<int>(state.numel()) - AEPD_STATE_HEADER;
  TORCH_CHECK(window > 0, "state tensor too small for ring buffer");
  (void)step;  // CUSUM state is step-agnostic; host tracks event steps
  auto stream = at::cuda::getCurrentCUDAStream();
  aepd_update_kernel<<<1, 32, 0, stream>>>(
      e_t.data_ptr<float>(), state.data_ptr<float>(), window,
      static_cast<float>(kappa), static_cast<float>(delta0),
      static_cast<float>(beta), static_cast<int>(max_transitions),
      static_cast<int>(sigma2_var_window));
  MEMFLOW_CUDA_CHECK(cudaGetLastError());
}

}  // namespace memflow
