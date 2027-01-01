#include "memflow/block_manager.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace memflow {

PhaseAwareBlockManager::PhaseAwareBlockManager(int block_size,
                                               int num_gpu_blocks,
                                               PcrpParams params)
    : block_size_(block_size),
      num_gpu_blocks_(num_gpu_blocks),
      params_(params) {
  for (int i = 0; i < num_gpu_blocks_; ++i) free_gpu_.insert(i);
  if (params_.m_max_tokens <= 0) {
    params_.m_max_tokens = num_gpu_blocks_ * block_size_;
  }
}

void PhaseAwareBlockManager::reset() {
  tokens_.clear();
  blocks_.clear();
  free_gpu_.clear();
  for (int i = 0; i < num_gpu_blocks_; ++i) free_gpu_.insert(i);
  next_block_id_ = 0;
}

void PhaseAwareBlockManager::register_tokens(
    const std::vector<int32_t>& token_ids, int64_t step) {
  for (int32_t tid : token_ids) {
    if (tokens_.count(tid)) continue;
    TokenScoreState s;
    s.last_hit = step;
    s.tier_enter_step = step;
    s.is_sink = tid < params_.num_sink_tokens;
    tokens_[tid] = s;
  }
}

void PhaseAwareBlockManager::observe_attention(const float* mass, int32_t n,
                                               int64_t step) {
  // Refresh last_hit only on above-uniform mass: softmax attention is
  // strictly positive, so m > 0 would refresh every token every step and
  // freeze the recency feature at a constant (PCRP degenerates to H2O).
  const float hit_thresh = n > 0 ? 1.0f / static_cast<float>(n) : 0.0f;
  for (int32_t j = 0; j < n; ++j) {
    auto it = tokens_.find(j);
    if (it == tokens_.end()) continue;
    float m = mass[j];
    it->second.cum_attn += m;
    const float lam = params_.attn_ema_lambda;
    it->second.attn_ema = lam * it->second.attn_ema + (1.f - lam) * m;
    if (m > hit_thresh) it->second.last_hit = step;
  }
}

float PhaseAwareBlockManager::mu_of(Phase phase) const {
  switch (phase) {
    case Phase::kContextScan:
      return params_.mu_i;
    case Phase::kReasoning:
      return params_.mu_ii;
    default:
      return params_.mu_iii;
  }
}

float PhaseAwareBlockManager::budget_frac(Phase phase) const {
  switch (phase) {
    case Phase::kContextScan:
      return params_.budget_frac_i;
    case Phase::kReasoning:
      return params_.budget_frac_ii;
    default:
      return params_.budget_frac_iii;
  }
}

int PhaseAwareBlockManager::nvme_evict_age(Phase phase) const {
  int w = params_.prefetch_horizon_w;
  switch (phase) {
    case Phase::kContextScan:
      return 3 * w;
    case Phase::kReasoning:
      return 3 * w;
    default:
      return 3 * w;
  }
}

int32_t PhaseAwareBlockManager::budget_tokens(Phase phase,
                                              int32_t seq_len) const {
  int m_max = params_.m_max_tokens > 0 ? params_.m_max_tokens : seq_len;
  return std::max(1, static_cast<int>(m_max * budget_frac(phase)));
}

float PhaseAwareBlockManager::recency_mass_scale(int64_t step) const {
  float hist = 0.f;
  float rec = 0.f;
  for (const auto& kv : tokens_) {
    if (kv.second.tier == QuantTier::kEvicted) continue;
    hist += kv.second.attn_ema;
    rec += std::exp(-params_.recency_gamma *
                    static_cast<float>(std::max<int64_t>(0, step - kv.second.last_hit)));
  }
  return rec <= 1e-12f ? 0.f : hist / rec;
}

float PhaseAwareBlockManager::score(int32_t token_id, Phase phase,
                                    int64_t step) const {
  auto it = tokens_.find(token_id);
  if (it == tokens_.end()) return -1e30f;
  const auto& m = it->second;
  float mu = mu_of(phase);
  float t = static_cast<float>(std::max<int64_t>(step, 1));
  float a_bar = m.attn_ema;
  float r = std::exp(-params_.recency_gamma *
                     static_cast<float>(std::max<int64_t>(0, step - m.last_hit)));
  float sink = m.is_sink ? params_.sink_bonus : 0.f;
  return mu * a_bar + (1.f - mu) * r * recency_scale_ + sink;
}

static bool on_cpu(QuantTier t) {
  return t == QuantTier::kCpuInt8 || t == QuantTier::kCpuInt4;
}
static bool on_nvme(QuantTier t) {
  return t == QuantTier::kNvmeInt4 || t == QuantTier::kNvmeInt2;
}

QuantTier PhaseAwareBlockManager::next_tier(QuantTier cur, Phase phase) const {
  // HBM fp16 → CPU int8 → NVMe int4 (Phase III: fp16 → int4 → int2)
  const bool p3 = phase == Phase::kSynthesis;
  if (cur == QuantTier::kHbmFp16)
    return p3 ? QuantTier::kCpuInt4 : QuantTier::kCpuInt8;
  if (on_cpu(cur)) return p3 ? QuantTier::kNvmeInt2 : QuantTier::kNvmeInt4;
  return QuantTier::kEvicted;
}

EvictionResult PhaseAwareBlockManager::evict(Phase phase, int64_t step,
                                             int32_t seq_len) {
  // Sort by score_φ; keep top k_max on HBM; demote / age-evict the rest
  std::vector<int32_t> resident;
  resident.reserve(tokens_.size());
  for (const auto& kv : tokens_) {
    if (kv.second.tier != QuantTier::kEvicted) resident.push_back(kv.first);
  }
  const int32_t k_max = budget_tokens(phase, seq_len);
  const int age_limit = nvme_evict_age(phase);
  recency_scale_ = recency_mass_scale(step);

  std::sort(resident.begin(), resident.end(), [&](int32_t a, int32_t b) {
    float sa = score(a, phase, step), sb = score(b, phase, step);
    return sa != sb ? sa > sb : a > b;
  });

  EvictionResult out;
  out.budget = k_max;

  for (size_t i = 0; i < resident.size(); ++i) {
    int32_t j = resident[i];
    auto& meta = tokens_[j];
    if (static_cast<int32_t>(i) < k_max) {
      if (meta.tier != QuantTier::kHbmFp16) {
        meta.tier = QuantTier::kHbmFp16;
        meta.tier_enter_step = step;
      }
      out.kept_hbm.push_back(j);
    } else {
      const int64_t age = step - meta.tier_enter_step;
      if (meta.tier == QuantTier::kHbmFp16 ||
          (on_cpu(meta.tier) && age >= params_.prefetch_horizon_w)) {
        meta.tier = next_tier(meta.tier, phase);
        meta.tier_enter_step = step;
      } else if (on_nvme(meta.tier) && age > age_limit) {
        meta.tier = QuantTier::kEvicted;
        out.evicted.push_back(j);
      } else if (phase == Phase::kSynthesis) {
        if (meta.tier == QuantTier::kCpuInt8) meta.tier = QuantTier::kCpuInt4;
        if (meta.tier == QuantTier::kNvmeInt4) meta.tier = QuantTier::kNvmeInt2;
      }
      out.demoted.emplace_back(j, meta.tier);
    }
  }
  return out;
}

std::vector<int32_t> PhaseAwareBlockManager::allocate(
    const std::vector<int32_t>& token_ids) {
  register_tokens(token_ids, 0);
  std::vector<int32_t> allocated;
  for (size_t i = 0; i < token_ids.size(); i += block_size_) {
    if (free_gpu_.empty()) reclaim();
    if (free_gpu_.empty()) {
      throw std::runtime_error("MemFlow OOM: no free GPU blocks");
    }
    int32_t bid = *free_gpu_.begin();
    free_gpu_.erase(free_gpu_.begin());
    BlockMeta meta;
    meta.block_id = bid;
    size_t end = std::min(i + block_size_, token_ids.size());
    meta.token_ids.assign(token_ids.begin() + i, token_ids.begin() + end);
    blocks_[bid] = meta;
    allocated.push_back(bid);
  }
  return allocated;
}

void PhaseAwareBlockManager::reclaim() {
  // Demote under Synthesis budget as emergency reclaim
  auto decision = evict(Phase::kSynthesis, /*step=*/1,
                        params_.m_max_tokens);
  for (const auto& p : decision.demoted) {
    (void)p;
  }
  // Free GPU slots whose tokens are no longer HBM
  for (auto& kv : blocks_) {
    bool any_hbm = false;
    for (int32_t tid : kv.second.token_ids) {
      auto it = tokens_.find(tid);
      if (it != tokens_.end() && it->second.tier == QuantTier::kHbmFp16) {
        any_hbm = true;
        break;
      }
    }
    if (!any_hbm) {
      kv.second.tier = QuantTier::kCpuInt8;
      free_gpu_.insert(kv.first);
    }
  }
}

std::vector<int32_t> PhaseAwareBlockManager::hbm_tokens() const {
  std::vector<int32_t> out;
  for (const auto& kv : tokens_) {
    if (kv.second.tier == QuantTier::kHbmFp16) out.push_back(kv.first);
  }
  std::sort(out.begin(), out.end());
  return out;
}

std::vector<int32_t> PhaseAwareBlockManager::cold_tokens() const {
  std::vector<int32_t> out;
  for (const auto& kv : tokens_) {
    if (on_cpu(kv.second.tier) || on_nvme(kv.second.tier)) {
      out.push_back(kv.first);
    }
  }
  return out;
}

}  // namespace memflow
