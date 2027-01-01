#pragma once

// Device-side PCRP (Phase-Conditioned Retention Policy).
//
// Token state lives in flat device arrays (cum_attn, last_hit, tier,
// tier_enter, is_sink); scoring and aging run as CUDA kernels and the phase
// label is read from device memory written by the AEPD kernel, so the whole
// sense→decide→act loop stays on the GPU.
//
//   score_φ(j,t) = μ_φ · ā_j^(t) + (1-μ_φ) · r_j^(t) + σ · 1[sink(j)]
//   ā_j^(t) = cum_attn_j / t,  r_j^(t) = exp(-γ (t - τ_j))
//
// Eviction keeps the top-k_max = ⌊M_φ / b_KV⌋ tokens HBM-resident. The rest
// go to the CPU tier, then NVMe after `cpu_dwell` steps, and are evicted
// after the phase-dependent NVMe age limit (3W / 2W / W).
// Tier ids: 0 HBM fp16, 1 CPU int8, 2 NVMe int4, 3 NVMe int2, 4 evicted,
// 5 CPU int4.

#include <torch/extension.h>

namespace memflow {

// Accumulate one decode step of attention mass into token state:
//   cum_attn[j] += mass[j];  last_hit[j] = t  where mass[j] > 1/N
// (above-uniform hit test, matching the Python reference).
void pcrp_observe_cuda(torch::Tensor mass,      // [N] float32 CUDA
                       torch::Tensor cum_attn,  // [N] float32 CUDA
                       torch::Tensor last_hit,  // [N] int32 CUDA
                       int64_t step);

// Phase-conditioned scores for all slots. `phase_dev` is a device int32/float
// scalar (typically a view into the AEPD state) so no host sync is needed.
// mu_tab is a device float32[3] (μ_I, μ_II, μ_III). Evicted slots
// (tier == kEvicted) receive -1e30 so they never re-enter the top-k.
torch::Tensor pcrp_score_cuda(torch::Tensor cum_attn,   // [N] f32
                              torch::Tensor last_hit,   // [N] i32
                              torch::Tensor tier,       // [N] i32
                              torch::Tensor is_sink,    // [N] u8/bool
                              torch::Tensor phase_dev,  // device scalar
                              torch::Tensor mu_tab,     // [3] f32 CUDA
                              double recency_gamma,
                              double sink_bonus,
                              int64_t step,
                              int64_t obs_steps,  // divisor for ā_j (<=0 → step)
                              double recency_scale);

// Age tokens ranked at positions ≥ k_max in `order` (descending score order)
// and promote positions < k_max back to HBM fp16. Permanently
// evict NVMe-resident tokens whose age exceeds the phase age limit.
// k_max, the phase, and the per-phase aging rules are all read from device
// memory, so the whole step completes without host synchronization.
// Rule tables are device int32[3] indexed by (phase - 1):
//   hbm_to_cpu_tab:  HBM demotion target   (I/II: CPU_INT8, III: CPU_INT4)
//   cpu_to_nvme_tab: CPU demotion target   (I/II: NVME_INT4, III: NVME_INT2)
//   age_limit_tab:   NVMe age limit steps  (I/II/III: 3W / 2W / W)
void pcrp_age_cuda(torch::Tensor order,           // [N] int64 CUDA (desc)
                   torch::Tensor k_max_dev,       // device i32 scalar
                   torch::Tensor tier,            // [N] i32 CUDA
                   torch::Tensor tier_enter,      // [N] i32 CUDA
                   torch::Tensor phase_dev,       // device scalar
                   int64_t step,
                   torch::Tensor hbm_to_cpu_tab,   // [3] i32 CUDA
                   torch::Tensor cpu_to_nvme_tab,  // [3] i32 CUDA
                   torch::Tensor age_limit_tab,    // [3] i32 CUDA
                   int64_t cpu_dwell);

}  // namespace memflow
