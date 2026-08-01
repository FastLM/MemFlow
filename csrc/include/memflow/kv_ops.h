#pragma once

#include <torch/extension.h>

namespace memflow {

// Gather rows from a packed KV table: src [T, D], indices [K] → [K, D]
torch::Tensor gather_kv_rows_cuda(const torch::Tensor& src,
                                  const torch::Tensor& indices);

}  // namespace memflow
