#pragma once

// Host-only common types (no CUDA headers) for CPU builds of AEPD / PCRP.

#include <cstdint>

namespace memflow {

enum class Phase : int32_t {
  kContextScan = 1,
  kReasoning = 2,
  kSynthesis = 3,
};

enum class QuantTier : int32_t {
  kHbmFp16 = 0,
  kCpuInt8 = 1,
  kNvmeInt4 = 2,
  kNvmeInt2 = 3,
  kEvicted = 4,
  kCpuInt4 = 5,  // Phase III CPU tier (appended to keep ids stable)
};

struct AepdParams {
  float kappa = 0.15f;
  float delta0 = 0.02f;
  float beta = 0.9f;
  int trailing_mean_window = 512;
  int max_transitions = 2;
  int refractory = 10;
  bool fire_on_rise = false;
};

struct PcrpParams {
  float mu_i = 0.85f;
  float mu_ii = 0.50f;
  float mu_iii = 0.15f;
  // Exponent rate in r_j = exp(-gamma * age); -ln(0.97) ~= 0.0305 =
  // per-step decay base 0.97 (soft recency window W_r ~ 200).
  float recency_gamma = 0.0305f;
  float sink_bonus = 5.0f;
  float attn_ema_lambda = 0.0f;
  int num_sink_tokens = 4;
  float budget_frac_i = 1.0f;
  float budget_frac_ii = 0.55f;
  float budget_frac_iii = 0.25f;
  int m_max_tokens = 0;
  int prefetch_horizon_w = 20;
};

}  // namespace memflow
