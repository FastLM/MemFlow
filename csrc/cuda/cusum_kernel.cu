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
    int var_window,
    int refractory,
    bool fire_on_rise) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;

  const float e_t = fminf(fmaxf(e_t_ptr[0], 0.f), 1.f);
  float* ring = state + AEPD_STATE_HEADER;
  int cnt = static_cast<int>(state[AEPD_IDX_COUNT]);
  int head = static_cast<int>(state[AEPD_IDX_HEAD]);
  float ring_sum = state[AEPD_IDX_RING_SUM];
  state[AEPD_IDX_FIRED] = 0.f;
  state[AEPD_IDX_E_RAW] = e_t;

  if (cnt == 0) {
    state[AEPD_IDX_EMA] = e_t;
    state[AEPD_IDX_PREV_EMA] = e_t;
    ring[0] = e_t;
    state[AEPD_IDX_RING_SUM] = e_t;
    state[AEPD_IDX_COUNT] = 1.f;
    state[AEPD_IDX_HEAD] = static_cast<float>(1 % window);
    return;
  }

  const float ema_prev = state[AEPD_IDX_EMA];
  const float ema = beta * ema_prev + (1.f - beta) * e_t;
  const float delta = ema - ema_prev;
  state[AEPD_IDX_PREV_EMA] = ema_prev;
  state[AEPD_IDX_EMA] = ema;
  state[AEPD_IDX_DELTA_EMA] = delta;

  int cooldown = static_cast<int>(state[AEPD_IDX_COOLDOWN]);
  const float x = cooldown > 0 ? e_t : ema;
  if (cnt < window) {
    ++cnt;
  } else {
    ring_sum -= ring[head];
  }
  ring[head] = x;
  ring_sum += x;
  head = (head + 1) % window;

  if (cooldown > 0) {
    --cooldown;
  } else {
    const float z = ema - ring_sum / static_cast<float>(cnt);
    float s_plus = fmaxf(0.f, beta * state[AEPD_IDX_S_PLUS] + (z - delta0));
    float s_minus = fmaxf(0.f, beta * state[AEPD_IDX_S_MINUS] - (z + delta0));
    const float move = fire_on_rise ? fabsf(delta) : fmaxf(0.f, -delta);
    float g = fmaxf(0.f, state[AEPD_IDX_G] + move - delta0);
    float score = fmaxf(s_minus, g);
    if (fire_on_rise) score = fmaxf(score, s_plus);
    const int transitions = static_cast<int>(state[AEPD_IDX_TRANSITIONS]);
    if (score > kappa && transitions < min(max_transitions, 2)) {
      state[AEPD_IDX_PHASE] = fminf(3.f, state[AEPD_IDX_PHASE] + 1.f);
      state[AEPD_IDX_TRANSITIONS] = static_cast<float>(transitions + 1);
      state[AEPD_IDX_FIRED] = 1.f;
      s_plus = s_minus = g = score = 0.f;
      ring[0] = e_t;
      ring_sum = e_t;
      cnt = 1;
      head = 1 % window;
      cooldown = refractory;
    }
    state[AEPD_IDX_S_PLUS] = s_plus;
    state[AEPD_IDX_S_MINUS] = s_minus;
    state[AEPD_IDX_G] = g;
    state[AEPD_IDX_SCORE] = score;
  }
  state[AEPD_IDX_COOLDOWN] = static_cast<float>(cooldown);
  state[AEPD_IDX_HEAD] = static_cast<float>(head);
  state[AEPD_IDX_RING_SUM] = ring_sum;
  state[AEPD_IDX_COUNT] = static_cast<float>(cnt);

  const int vw = min(cnt, var_window);
  float var = 0.f;
  if (vw > 1) {
    float mean = 0.f;
    for (int i = 0; i < vw; ++i) mean += ring[(head - 1 - i + window) % window];
    mean /= static_cast<float>(vw);
    for (int i = 0; i < vw; ++i) {
      const float d = ring[(head - 1 - i + window) % window] - mean;
      var += d * d;
    }
    var /= static_cast<float>(vw);
  }
  state[AEPD_IDX_SIGMA2] = var;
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
                      int64_t sigma2_var_window,
                      int64_t refractory,
                      bool fire_on_rise) {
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
      static_cast<int>(sigma2_var_window), static_cast<int>(refractory),
      fire_on_rise);
  MEMFLOW_CUDA_CHECK(cudaGetLastError());
}

}  // namespace memflow
