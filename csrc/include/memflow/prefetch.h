#pragma once

#include "memflow/common.cuh"
#include <cuda_runtime.h>
#include <cstdint>
#include <vector>

namespace memflow {

// Asynchronous prefetch I/O manager.
// Prefetch DMA uses pinned host buffers, queue depth 8, and respects
// B_pf ≤ 0.3 B_PCIe. Staging only — PCRP owns live HBM eviction.
//
// F_t = top-K_{j ∉ HBM} score_{φ̂_{t+W}}(j, t+W)

struct PrefetchRequest {
  int64_t step = 0;
  Phase predicted_phase = Phase::kReasoning;
  std::vector<int32_t> token_ids;
  float probability = 0.f;
  size_t bytes = 0;
};

class AsyncPrefetchManager {
 public:
  AsyncPrefetchManager(int queue_depth = 8,
                       float pcie_cap_frac = 0.30f,
                       size_t chunk_bytes = 2 * 1024 * 1024);
  ~AsyncPrefetchManager();

  AsyncPrefetchManager(const AsyncPrefetchManager&) = delete;
  AsyncPrefetchManager& operator=(const AsyncPrefetchManager&) = delete;

  // Enqueue host→device copies for cold KV blocks into a staging buffer.
  // `host_ptrs[i]` / `device_ptrs[i]` correspond to `token_ids[i]`, each
  // of size `bytes_per_token`.
  PrefetchRequest enqueue(int64_t step,
                          Phase predicted_phase,
                          float probability,
                          const std::vector<int32_t>& token_ids,
                          const std::vector<void*>& host_ptrs,
                          const std::vector<void*>& device_ptrs,
                          size_t bytes_per_token);

  // Poll completions; returns number of finished transfers this call.
  int poll();

  // Wait for all in-flight copies.
  void sync();

  void release_staging();
  const std::vector<int32_t>& staging_tokens() const { return staging_; }
  bool busy() const { return inflight_ > 0; }

 private:
  struct Slot {
    cudaStream_t stream = nullptr;
    cudaEvent_t event = nullptr;
    bool active = false;
    int32_t token_id = -1;
  };

  int queue_depth_;
  float pcie_cap_frac_;
  size_t chunk_bytes_;
  std::vector<Slot> slots_;
  std::vector<int32_t> staging_;
  int inflight_ = 0;
  size_t bytes_inflight_ = 0;
};

}  // namespace memflow
