#pragma once

#include "memflow/common.h"
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace memflow {

// Phase-aware KV block manager (vLLM-style block table).
// Owns the GPU block table; PCRP decides which logical tokens stay on HBM.
//
// score_φ(j,t) = μ_φ · ā_j + (1−μ_φ) · r_j + σ · 1[sink(j)]
// k_max = ⌊M_φ / b_KV⌋; demote rank > k_max through quantization tiers.

struct BlockMeta {
  int32_t block_id = -1;
  std::vector<int32_t> token_ids;
  QuantTier tier = QuantTier::kHbmFp16;
  int64_t tier_enter_step = 0;
  float cum_attn = 0.f;
  int64_t last_hit = 0;
  bool is_sink = false;
};

struct TokenScoreState {
  float cum_attn = 0.f;
  float attn_ema = 0.f;
  int64_t last_hit = 0;
  QuantTier tier = QuantTier::kHbmFp16;
  int64_t tier_enter_step = 0;
  bool is_sink = false;
};

struct EvictionResult {
  std::vector<int32_t> kept_hbm;
  std::vector<std::pair<int32_t, QuantTier>> demoted;
  std::vector<int32_t> evicted;
  int32_t budget = 0;
};

class PhaseAwareBlockManager {
 public:
  PhaseAwareBlockManager(int block_size,
                         int num_gpu_blocks,
                         PcrpParams params);

  void reset();
  void register_tokens(const std::vector<int32_t>& token_ids, int64_t step);
  void observe_attention(const float* mass, int32_t n, int64_t step);

  EvictionResult evict(Phase phase, int64_t step, int32_t seq_len);

  // Allocate contiguous GPU blocks for token_ids (page-aligned).
  std::vector<int32_t> allocate(const std::vector<int32_t>& token_ids);

  std::vector<int32_t> hbm_tokens() const;
  std::vector<int32_t> cold_tokens() const;
  const std::unordered_map<int32_t, TokenScoreState>& tokens() const {
    return tokens_;
  }

  float score(int32_t token_id, Phase phase, int64_t step) const;
  float recency_mass_scale(int64_t step) const;
  int32_t budget_tokens(Phase phase, int32_t seq_len) const;

 private:
  QuantTier next_tier(QuantTier cur, Phase phase) const;
  int nvme_evict_age(Phase phase) const;
  float mu_of(Phase phase) const;
  float budget_frac(Phase phase) const;
  void reclaim();

  int block_size_;
  int num_gpu_blocks_;
  PcrpParams params_;
  float recency_scale_ = 1.f;
  std::unordered_map<int32_t, TokenScoreState> tokens_;
  std::unordered_map<int32_t, BlockMeta> blocks_;
  std::unordered_set<int32_t> free_gpu_;
  int32_t next_block_id_ = 0;
};

}  // namespace memflow
