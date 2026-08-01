#pragma once

#include <torch/extension.h>
#include <cstdint>

namespace memflow {

// Symmetric per-tensor quantization for KV aging (Table 1):
//   HBM fp16 → CPU int8 → NVMe int4 / int2
//
// Packs into int8 storage; for int4/int2, two/four values share a byte
// logically (we store expanded int8 codes + scale for simplicity in the
// reference kernel; a production path would bit-pack).

struct QuantizedKV {
  torch::Tensor q_key;    // int8
  torch::Tensor q_value;  // int8
  torch::Tensor scale_k;  // float32 scalar or per-channel
  torch::Tensor scale_v;
  int bits;  // 8, 4, or 2
};

QuantizedKV quantize_kv_cuda(const torch::Tensor& key,
                             const torch::Tensor& value,
                             int bits);

std::tuple<torch::Tensor, torch::Tensor> dequantize_kv_cuda(
    const torch::Tensor& q_key,
    const torch::Tensor& q_value,
    const torch::Tensor& scale_k,
    const torch::Tensor& scale_v,
    int bits);

// In-place absmax scale for a flat tensor; returns scale.
torch::Tensor absmax_scale_cuda(const torch::Tensor& x, int bits);

}  // namespace memflow
