#pragma once

#include "memflow/common.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <stdexcept>

namespace memflow {

#define MEMFLOW_CUDA_CHECK(expr)                                                 \
  do {                                                                           \
    cudaError_t err = (expr);                                                    \
    if (err != cudaSuccess) {                                                    \
      std::fprintf(stderr, "MemFlow CUDA error %s:%d: %s\n", __FILE__, __LINE__, \
                   cudaGetErrorString(err));                                     \
      throw std::runtime_error(cudaGetErrorString(err));                         \
    }                                                                            \
  } while (0)

inline int ceil_div(int a, int b) { return (a + b - 1) / b; }

}  // namespace memflow
