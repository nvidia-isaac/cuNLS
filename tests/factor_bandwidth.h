/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// Efficiency column of the factor benchmarks (tests/factor_benchmark*_test.cpp): the bandwidth
// of the residuals and Jacobians an Evaluate writes, as GB/s and as % of this GPU's
// device-to-device copy bandwidth (measured once). Outputs only, so the % is a lower bound of
// the memory traffic: factors whose outputs dominate (most of them) should be near 100%.

#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

#include "cunls/common/helper.h"

namespace cunls {
namespace bench {

/** Device-to-device copy bandwidth in GB/s (read + written bytes), measured on first use. */
inline double CopyBandwidthGBs() {
  static const double bandwidth = [] {
    const size_t bytes = size_t(256) << 20;
    void *a = nullptr, *b = nullptr;
    THROW_ON_CUDA_ERROR(cudaMalloc(&a, bytes));
    THROW_ON_CUDA_ERROR(cudaMalloc(&b, bytes));
    cudaEvent_t start, stop;
    THROW_ON_CUDA_ERROR(cudaEventCreate(&start));
    THROW_ON_CUDA_ERROR(cudaEventCreate(&stop));
    std::vector<float> ms;
    for (int r = 0; r < 13; ++r) {
      THROW_ON_CUDA_ERROR(cudaEventRecord(start));
      THROW_ON_CUDA_ERROR(cudaMemcpyAsync(b, a, bytes, cudaMemcpyDeviceToDevice));
      THROW_ON_CUDA_ERROR(cudaEventRecord(stop));
      THROW_ON_CUDA_ERROR(cudaEventSynchronize(stop));
      float t = 0.f;
      THROW_ON_CUDA_ERROR(cudaEventElapsedTime(&t, start, stop));
      if (r >= 3) {
        ms.push_back(t);
      }
    }
    std::sort(ms.begin(), ms.end());
    THROW_ON_CUDA_ERROR(cudaEventDestroy(start));
    THROW_ON_CUDA_ERROR(cudaEventDestroy(stop));
    THROW_ON_CUDA_ERROR(cudaFree(a));
    THROW_ON_CUDA_ERROR(cudaFree(b));
    return 2.0 * bytes / (ms[ms.size() / 2] * 1e6);
  }();
  return bandwidth;
}

/** " out_GBs=... copy=..%": `items` items of m residuals and an m x cols Jacobian in `us`. */
inline std::string OutputBandwidth(size_t items, size_t m, size_t cols, double us) {
  const double gbs = 4.0 * items * (m + m * cols) / (us * 1e3);
  char text[64];
  std::snprintf(text, sizeof(text), " out_GBs=%7.1f copy=%4.0f%%", gbs,
                100.0 * gbs / CopyBandwidthGBs());
  return text;
}

}  // namespace bench
}  // namespace cunls
