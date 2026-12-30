#pragma once

// Device-side AEPD (Attention Entropy Phase Detector).
//
// The CUSUM controller state lives entirely on the GPU: the fused entropy
// kernel produces E_t as a device scalar and a single-block kernel applies
// the O(1) EMA + Page-CUSUM update in place. The phase label is consumed on
// device by the PCRP scoring kernel, so the decode loop performs no host
// synchronization; telemetry is read back with non-blocking copies only.
//
//   Ê_t = β Ê_{t-1} + (1-β) E_t
//   S⁺_t = max{0, β S⁺_{t-1} + (z_t - δ₀)}     z_t = Ê_t - μ̂_t (trailing mean)
//   S⁻_t = max{0, β S⁻_{t-1} - (z_t + δ₀)}
//   g_t  = max{0, g_{t-1} + max(0, -ΔÊ_t) - δ₀}
//   fire if max(S⁻, g) > κ  (S⁺ included only with fire_on_rise)
//   after a fire the baseline restarts and detection pauses `refractory` steps
//
// State layout (float32 tensor, length AEPD_STATE_HEADER + window):
//   [0]  ema            [1]  prev_ema       [2]  s_plus        [3]  s_minus
//   [4]  score          [5]  ring_sum       [6]  count         [7]  head
//   [8]  phase (1/2/3)  [9]  transitions    [10] fired (0/1)   [11] ΔÊ (signed)
//   [12] sigma2         [13] e_t (raw)      [14] cooldown      [15] g
//   [16 .. 16+window)   ring buffer for the trailing baseline μ̂

#include <torch/extension.h>

namespace memflow {

constexpr int AEPD_STATE_HEADER = 16;

// Indices into the state header (kept in sync with memflow/gpu.py).
constexpr int AEPD_IDX_EMA = 0;
constexpr int AEPD_IDX_PREV_EMA = 1;
constexpr int AEPD_IDX_S_PLUS = 2;
constexpr int AEPD_IDX_S_MINUS = 3;
constexpr int AEPD_IDX_SCORE = 4;
constexpr int AEPD_IDX_RING_SUM = 5;
constexpr int AEPD_IDX_COUNT = 6;
constexpr int AEPD_IDX_HEAD = 7;
constexpr int AEPD_IDX_PHASE = 8;
constexpr int AEPD_IDX_TRANSITIONS = 9;
constexpr int AEPD_IDX_FIRED = 10;
constexpr int AEPD_IDX_DELTA_EMA = 11;
constexpr int AEPD_IDX_SIGMA2 = 12;
constexpr int AEPD_IDX_E_RAW = 13;
constexpr int AEPD_IDX_COOLDOWN = 14;
constexpr int AEPD_IDX_G = 15;

// Allocate a zero-initialized device state tensor with a `window`-slot ring.
torch::Tensor aepd_state_new_cuda(int64_t window, torch::Device device);

// In-place O(1)-ish CUSUM update from a device entropy scalar.
// `e_t` must be a CUDA float tensor with numel() == 1 (no host sync).
// `sigma2_var_window` bounds the rolling-variance pass.
void aepd_update_cuda(torch::Tensor e_t,
                      torch::Tensor state,
                      int64_t step,
                      double kappa,
                      double delta0,
                      double beta,
                      int64_t max_transitions,
                      int64_t sigma2_var_window,
                      int64_t refractory,
                      bool fire_on_rise);

}  // namespace memflow
