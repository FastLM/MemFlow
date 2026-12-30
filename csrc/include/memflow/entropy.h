#pragma once

#include <torch/extension.h>
#include <cstdint>

namespace memflow {

// Fused attention-entropy aggregation.
//
// Given attention probabilities α^{(ℓ,h)}_{t,j} with shape [L, H, S]
// (or [B, L, H, S]), compute:
//   H^{(ℓ,h)}_t = -Σ_j α log α
//   H̄_t = (L H)^{-1} Σ_{ℓ,h} H^{(ℓ,h)}_t
//   E_t = H̄_t / log(t)
//
// Also exports per-head entropies for optional debugging.
// Complexity: O(L H S) work, O(L H) reductions — no extra pass over the
// transformer prefix beyond the attention map already produced.

// attn_probs: float32/float16 CUDA tensor [L, H, S] or [B, L, H, S]
// step: decode step t (used as log-normalizer; must be >= 2)
// Returns scalar E_t on CPU (float).
float attention_entropy_cuda(const torch::Tensor& attn_probs, int64_t step);

// Same reduction but also writes per-head entropies [L, H] (CUDA float32).
float attention_entropy_with_heads_cuda(const torch::Tensor& attn_probs,
                                        int64_t step,
                                        torch::Tensor& head_entropies);

// Online path: accumulate entropy from unnormalized attention logits
// using a numerically stable log-sum-exp pass (fused softmax + entropy).
// logits: [L, H, S] float16/float32 CUDA
float attention_entropy_from_logits_cuda(const torch::Tensor& logits,
                                         int64_t step);

// Device-scalar variant for the GPU control plane: returns E_t as a
// CUDA float32 tensor of shape [1] WITHOUT synchronizing the host, so the
// AEPD CUSUM kernel can consume it directly on device.
torch::Tensor attention_entropy_device_cuda(const torch::Tensor& attn_probs,
                                            int64_t step);

// CPU reference (tests / fallback)
float attention_entropy_cpu(const torch::Tensor& attn_probs, int64_t step);

}  // namespace memflow
