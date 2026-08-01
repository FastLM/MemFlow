#include "memflow/prefetch.h"

#include <algorithm>
#include <stdexcept>

namespace memflow {

AsyncPrefetchManager::AsyncPrefetchManager(int queue_depth,
                                           float pcie_cap_frac,
                                           size_t chunk_bytes)
    : queue_depth_(queue_depth),
      pcie_cap_frac_(pcie_cap_frac),
      chunk_bytes_(chunk_bytes) {
  slots_.resize(queue_depth_);
  for (auto& s : slots_) {
    MEMFLOW_CUDA_CHECK(cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking));
    MEMFLOW_CUDA_CHECK(cudaEventCreateWithFlags(&s.event, cudaEventDisableTiming));
  }
}

AsyncPrefetchManager::~AsyncPrefetchManager() {
  try {
    sync();
  } catch (...) {
  }
  for (auto& s : slots_) {
    if (s.event) cudaEventDestroy(s.event);
    if (s.stream) cudaStreamDestroy(s.stream);
  }
}

PrefetchRequest AsyncPrefetchManager::enqueue(
    int64_t step,
    Phase predicted_phase,
    float probability,
    const std::vector<int32_t>& token_ids,
    const std::vector<void*>& host_ptrs,
    const std::vector<void*>& device_ptrs,
    size_t bytes_per_token) {
  if (token_ids.size() != host_ptrs.size() ||
      token_ids.size() != device_ptrs.size()) {
    throw std::invalid_argument("prefetch ptr/token size mismatch");
  }

  // Cap outstanding bytes ≈ pcie_cap_frac * chunk budget (simplified)
  const size_t max_bytes =
      static_cast<size_t>(pcie_cap_frac_ * 12.0 * 1e9 / 8.0 / 1000.0);
  size_t budget = max_bytes > 0 ? max_bytes : chunk_bytes_ * queue_depth_;

  PrefetchRequest req;
  req.step = step;
  req.predicted_phase = predicted_phase;
  req.probability = probability;

  poll();  // free completed slots

  for (size_t i = 0; i < token_ids.size(); ++i) {
    if (bytes_inflight_ + bytes_per_token > budget) break;

    // Find free slot
    int slot_i = -1;
    for (int s = 0; s < queue_depth_; ++s) {
      if (!slots_[s].active) {
        slot_i = s;
        break;
      }
    }
    if (slot_i < 0) {
      poll();
      for (int s = 0; s < queue_depth_; ++s) {
        if (!slots_[s].active) {
          slot_i = s;
          break;
        }
      }
    }
    if (slot_i < 0) break;

    auto& slot = slots_[slot_i];
    // Chunked async D2H/H2D — here host→device staging
    size_t remaining = bytes_per_token;
    char* h = static_cast<char*>(host_ptrs[i]);
    char* d = static_cast<char*>(device_ptrs[i]);
    while (remaining > 0) {
      size_t n = std::min(remaining, chunk_bytes_);
      MEMFLOW_CUDA_CHECK(cudaMemcpyAsync(d, h, n, cudaMemcpyHostToDevice, slot.stream));
      h += n;
      d += n;
      remaining -= n;
    }
    MEMFLOW_CUDA_CHECK(cudaEventRecord(slot.event, slot.stream));
    slot.active = true;
    slot.token_id = token_ids[i];
    ++inflight_;
    bytes_inflight_ += bytes_per_token;
    staging_.push_back(token_ids[i]);
    req.token_ids.push_back(token_ids[i]);
    req.bytes += bytes_per_token;
  }
  return req;
}

int AsyncPrefetchManager::poll() {
  int done = 0;
  for (auto& s : slots_) {
    if (!s.active) continue;
    cudaError_t st = cudaEventQuery(s.event);
    if (st == cudaSuccess) {
      s.active = false;
      --inflight_;
      ++done;
    } else if (st != cudaErrorNotReady) {
      MEMFLOW_CUDA_CHECK(st);
    }
  }
  if (inflight_ == 0) bytes_inflight_ = 0;
  return done;
}

void AsyncPrefetchManager::sync() {
  for (auto& s : slots_) {
    if (s.active) {
      MEMFLOW_CUDA_CHECK(cudaEventSynchronize(s.event));
      s.active = false;
    }
  }
  inflight_ = 0;
  bytes_inflight_ = 0;
}

void AsyncPrefetchManager::release_staging() {
  staging_.clear();
}

}  // namespace memflow
