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
  s_plus_ = s_minus_ = g_ = score_ = 0.f;
  cooldown_ = 0;
  phase_ = Phase::kContextScan;
  transitions_ = 0;
  initialized_ = false;
  history_.clear();
  baseline_.clear();
  events_.clear();
}

bool AepdController::update(float e_t, int64_t step) {
  e_t = std::min(1.f, std::max(0.f, e_t));
  auto push_baseline = [&](float x) {
    baseline_.push_back(x);
    while (static_cast<int>(baseline_.size()) >
           std::max(1, params_.trailing_mean_window))
      baseline_.pop_front();
  };
  if (!initialized_) {
    ema_ = prev_ema_ = e_t;
    history_.push_back(e_t);
    push_baseline(e_t);
    initialized_ = true;
    return false;
  }

  const float beta = params_.beta;
  prev_ema_ = ema_;
  ema_ = beta * ema_ + (1.f - beta) * e_t;
  history_.push_back(ema_);
  if (history_.size() > 128) history_.pop_front();

  if (cooldown_ > 0) {
    --cooldown_;
    push_baseline(e_t);
    return false;
  }
  push_baseline(ema_);
  const float mu_hat =
      std::accumulate(baseline_.begin(), baseline_.end(), 0.f) /
      static_cast<float>(baseline_.size());
  const float z = ema_ - mu_hat;
  const float d0 = params_.delta0;

  s_plus_ = std::max(0.f, beta * s_plus_ + (z - d0));
  s_minus_ = std::max(0.f, beta * s_minus_ - (z + d0));
  const float delta = ema_ - prev_ema_;
  const float move =
      params_.fire_on_rise ? std::fabs(delta) : std::max(0.f, -delta);
  g_ = std::max(0.f, g_ + move - d0);

  float score = std::max(s_minus_, g_);
  if (params_.fire_on_rise) score = std::max(score, s_plus_);
  score_ = score;
  if (score > params_.kappa &&
      transitions_ < std::min(params_.max_transitions, 2)) {
    Phase from = phase_;
    phase_ = static_cast<Phase>(std::min(3, static_cast<int>(phase_) + 1));
    ++transitions_;
    s_plus_ = s_minus_ = g_ = score_ = 0.f;
    baseline_.clear();
    push_baseline(e_t);
    cooldown_ = params_.refractory;
    events_.push_back(PhaseEvent{step, from, phase_, score, ema_});
    return true;
  }
  return false;
}

AepdFeature AepdController::feature() const {
  const float delta = ema_ - prev_ema_;
  const int var_w = static_cast<int>(history_.size());
  float sigma2 = 0.f;
  if (var_w > 1) {
    float mean = std::accumulate(history_.begin(), history_.end(), 0.f) /
                 static_cast<float>(var_w);
    float acc = 0.f;
    for (float x : history_) acc += (x - mean) * (x - mean);
    sigma2 = acc / static_cast<float>(var_w);
  }
  return AepdFeature{ema_, delta, score_, sigma2};
}

}  // namespace memflow
