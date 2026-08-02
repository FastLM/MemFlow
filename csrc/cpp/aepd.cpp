#include "memflow/aepd.h"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace memflow {

AepdController::AepdController(AepdParams params) : params_(params) {
  history_ = std::deque<float>();
}

void AepdController::reset() {
  ema_ = prev_ema_ = 0.f;
  s_plus_ = s_minus_ = g_ = 0.f;
  phase_ = Phase::kContextScan;
  transitions_ = 0;
  initialized_ = false;
  history_.clear();
  events_.clear();
}

bool AepdController::update(float e_t, int64_t step) {
  e_t = std::min(1.f, std::max(0.f, e_t));
  if (!initialized_) {
    ema_ = prev_ema_ = e_t;
    history_.push_back(e_t);
    initialized_ = true;
    return false;
  }

  const float beta = params_.beta;
  prev_ema_ = ema_;
  ema_ = beta * ema_ + (1.f - beta) * e_t;

  history_.push_back(ema_);
  while (static_cast<int>(history_.size()) > params_.trailing_mean_window) {
    history_.pop_front();
  }

  float mu_hat =
      std::accumulate(history_.begin(), history_.end(), 0.f) / history_.size();
  float z = ema_ - mu_hat;
  const float d0 = params_.delta0;

  // S⁺_t = max{0, β S⁺_{t-1} + (z_t - δ₀)}
  // S⁻_t = max{0, β S⁻_{t-1} - (z_t + δ₀)}
  s_plus_ = std::max(0.f, beta * s_plus_ + (z - d0));
  s_minus_ = std::max(0.f, beta * s_minus_ - (z + d0));

  // g_t = max{0, g_{t-1} + |Ê_t - Ê_{t-1}| - δ₀}
  const float delta_ema = std::fabs(ema_ - prev_ema_);
  g_ = std::max(0.f, g_ + delta_ema - d0);

  const float score = std::max(std::max(s_plus_, s_minus_), g_);
  if (score > params_.kappa && transitions_ < params_.max_transitions) {
    Phase from = phase_;
    if (phase_ == Phase::kContextScan) {
      phase_ = Phase::kReasoning;
    } else if (phase_ == Phase::kReasoning) {
      phase_ = Phase::kSynthesis;
    }
    ++transitions_;
    s_plus_ = s_minus_ = g_ = 0.f;
    events_.push_back(PhaseEvent{step, from, phase_, score, ema_});
    return true;
  }
  return false;
}

AepdFeature AepdController::feature() const {
  float delta = 0.f;
  if (history_.size() >= 2) {
    auto it = history_.end();
    float last = *--it;
    float prev = *--it;
    delta = last - prev;
  }
  // Rolling variance over last min(|hist|, 128)
  const int var_w = std::min<int>(static_cast<int>(history_.size()), 128);
  float sigma2 = 0.f;
  if (var_w > 1) {
    auto start = history_.end() - var_w;
    float mean =
        std::accumulate(start, history_.end(), 0.f) / static_cast<float>(var_w);
    float acc = 0.f;
    for (auto it = start; it != history_.end(); ++it) {
      float d = *it - mean;
      acc += d * d;
    }
    sigma2 = acc / static_cast<float>(var_w);
  }
  return AepdFeature{ema_, delta, g_, sigma2};
}

}  // namespace memflow
