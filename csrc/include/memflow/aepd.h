#pragma once

#include "memflow/common.h"
#include <deque>
#include <vector>

namespace memflow {

// O(1)-update Attention Entropy Phase Detector controller (Eq. 4–5, App. C).
// Pure host-side scalar state machine; entropy E_t arrives from the CUDA
// reduction each decode step.

struct PhaseEvent {
  int64_t step;
  Phase from;
  Phase to;
  float cusum;
  float entropy;
};

struct AepdFeature {
  float ema;      // Ê_t
  float delta;    // ΔÊ_t
  float g;        // one-sided CUSUM g_t
  float sigma2;   // rolling variance of Ê
};

class AepdController {
 public:
  explicit AepdController(AepdParams params = {});

  void reset();

  // Ingest E_t at decode step t. Returns true if a phase boundary fired.
  bool update(float e_t, int64_t step);

  Phase phase() const { return phase_; }
  int transitions() const { return transitions_; }
  float ema() const { return ema_; }
  float g() const { return g_; }
  AepdFeature feature() const;
  const std::vector<PhaseEvent>& events() const { return events_; }

 private:
  AepdParams params_;
  float ema_ = 0.f;
  float prev_ema_ = 0.f;
  float s_plus_ = 0.f;
  float s_minus_ = 0.f;
  float g_ = 0.f;
  Phase phase_ = Phase::kContextScan;
  int transitions_ = 0;
  bool initialized_ = false;
  std::deque<float> history_;
  std::vector<PhaseEvent> events_;
};

}  // namespace memflow
