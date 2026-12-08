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

// CUDA plumbing for the example: error checks, device buffers, grid sizes, a timer, a norm.
// Nothing cuNLSDx-specific.

#pragma once

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK_CUDA(call)                                                               \
  do {                                                                                 \
    const cudaError_t _e = (call);                                                     \
    if (_e != cudaSuccess) {                                                           \
      std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
      std::exit(1);                                                                    \
    }                                                                                  \
  } while (0)

/** n zeroed elements of device memory (the example keeps them until the process exits). */
template <class T>
T *DeviceAlloc(size_t n) {
  T *p;
  CHECK_CUDA(cudaMalloc(&p, n * sizeof(T)));
  CHECK_CUDA(cudaMemset(p, 0, n * sizeof(T)));
  return p;
}

/** A device copy of `host`. */
template <class T>
T *Upload(const std::vector<T> &host) {
  T *p = DeviceAlloc<T>(host.size());
  CHECK_CUDA(cudaMemcpy(p, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
  return p;
}

/** A host copy of n elements at `device` (waits for the work before it). */
template <class T>
std::vector<T> Download(const T *device, size_t n) {
  std::vector<T> host(n);
  CHECK_CUDA(cudaMemcpy(host.data(), device, n * sizeof(T), cudaMemcpyDeviceToHost));
  return host;
}

/** Blocks of `threads` that cover n factors. */
inline unsigned Blocks(int n, int threads) { return (n + threads - 1) / threads; }

/** Wall-clock time since construction, in milliseconds, once the GPU's work has finished. */
struct Timer {
  std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
  double Milliseconds() const {
    CHECK_CUDA(cudaDeviceSynchronize());
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
        .count();
  }
};

/** |v|² of n floats, on one thread. */
__device__ inline float SquaredNorm(const float *v, int n) {
  float sum = 0.f;
  for (int i = 0; i < n; ++i) {
    sum += v[i] * v[i];
  }
  return sum;
}
