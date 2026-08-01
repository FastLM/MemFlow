// CPU reference for Def. 1 macro entropy (also used when CUDA is unavailable).

#include "memflow/entropy.h"

#include <cmath>

namespace memflow {

float attention_entropy_cpu(const torch::Tensor& attn_probs, int64_t step) {
  auto t = attn_probs.contiguous().to(torch::kFloat32).cpu();
  if (t.dim() == 4) t = t.squeeze(0);
  if (t.dim() == 2) t = t.unsqueeze(0);
  TORCH_CHECK(t.dim() == 3, "expected [L,H,S]");
  const int L = static_cast<int>(t.size(0));
  const int H = static_cast<int>(t.size(1));
  const int S = static_cast<int>(t.size(2));
  auto acc = t.accessor<float, 3>();
  double h_sum = 0.0;
  for (int l = 0; l < L; ++l) {
    for (int h = 0; h < H; ++h) {
      double ent = 0.0;
      for (int j = 0; j < S; ++j) {
        double p = std::max(static_cast<double>(acc[l][h][j]), 1e-12);
        ent += -p * std::log(p);
      }
      h_sum += ent;
    }
  }
  double h_bar = h_sum / (L * H);
  double e = h_bar / std::log(static_cast<double>(std::max<int64_t>(step, 2)));
  if (e < 0) e = 0;
  if (e > 1) e = 1;
  return static_cast<float>(e);
}

#ifndef MEMFLOW_WITH_CUDA
float attention_entropy_cuda(const torch::Tensor& attn_probs, int64_t step) {
  return attention_entropy_cpu(attn_probs, step);
}

float attention_entropy_with_heads_cuda(const torch::Tensor& attn_probs,
                                        int64_t step,
                                        torch::Tensor& head_entropies) {
  auto t = attn_probs.contiguous().to(torch::kFloat32).cpu();
  if (t.dim() == 4) t = t.squeeze(0);
  if (t.dim() == 2) t = t.unsqueeze(0);
  const int L = static_cast<int>(t.size(0));
  const int H = static_cast<int>(t.size(1));
  const int S = static_cast<int>(t.size(2));
  head_entropies = torch::empty({L, H}, torch::kFloat32);
  auto acc = t.accessor<float, 3>();
  auto out = head_entropies.accessor<float, 2>();
  for (int l = 0; l < L; ++l) {
    for (int h = 0; h < H; ++h) {
      double ent = 0.0;
      for (int j = 0; j < S; ++j) {
        double p = std::max(static_cast<double>(acc[l][h][j]), 1e-12);
        ent += -p * std::log(p);
      }
      out[l][h] = static_cast<float>(ent);
    }
  }
  return attention_entropy_cpu(attn_probs, step);
}

float attention_entropy_from_logits_cuda(const torch::Tensor& logits,
                                         int64_t step) {
  auto p = torch::softmax(logits.to(torch::kFloat32), /*dim=*/-1);
  return attention_entropy_cpu(p, step);
}
#endif

}  // namespace memflow
