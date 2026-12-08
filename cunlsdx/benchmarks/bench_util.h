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

// Shared helpers of the cuNLSDx benchmarks: CUDA checks, device buffers, a kernel timer (median
// of repetitions, CUDA events), and the reference bandwidth every result is compared against:
// the device-to-device copy bandwidth measured on this GPU (bytes read + written per second).
// Not part of the library.

#pragma once

#include <cuda_runtime.h>

#include <algorithm>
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

namespace bench {

/** A device array of T (no copy; moves only). */
template <typename T>
struct Buffer {
  T *ptr = nullptr;
  size_t count = 0;
  Buffer() = default;
  explicit Buffer(size_t n) : count(n) {
    if (n > 0) {
      CHECK_CUDA(cudaMalloc(&ptr, n * sizeof(T)));
    }
  }
  explicit Buffer(const std::vector<T> &host) : Buffer(host.size()) {
    if (count > 0) {
      CHECK_CUDA(cudaMemcpy(ptr, host.data(), count * sizeof(T), cudaMemcpyHostToDevice));
    }
  }
  Buffer(Buffer &&o) noexcept : ptr(o.ptr), count(o.count) { o.ptr = nullptr; }
  Buffer &operator=(Buffer &&o) noexcept {
    std::swap(ptr, o.ptr);
    std::swap(count, o.count);
    return *this;
  }
  Buffer(const Buffer &) = delete;
  ~Buffer() {
    if (ptr != nullptr) {
      cudaFree(ptr);
    }
  }
  std::vector<T> ToHost() const {
    std::vector<T> host(count);
    if (count > 0) {
      CHECK_CUDA(cudaMemcpy(host.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
    }
    return host;
  }
};

/**
 * Median time in microseconds of `launch` (which enqueues work on the default stream) over
 * `reps` runs after `warmup` runs. `before`, if given, runs before each launch, untimed (e.g.
 * zeroing an accumulator).
 */
template <typename Launch, typename Before>
double MedianMicroseconds(Launch launch, Before before, int reps = 21, int warmup = 3) {
  cudaEvent_t start, stop;
  CHECK_CUDA(cudaEventCreate(&start));
  CHECK_CUDA(cudaEventCreate(&stop));
  std::vector<float> times;
  for (int r = 0; r < warmup + reps; ++r) {
    before();
    CHECK_CUDA(cudaEventRecord(start));
    launch();
    CHECK_CUDA(cudaEventRecord(stop));
    CHECK_CUDA(cudaEventSynchronize(stop));
    CHECK_CUDA(cudaGetLastError());
    float ms = 0.f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));
    if (r >= warmup) {
      times.push_back(ms * 1e3f);
    }
  }
  CHECK_CUDA(cudaEventDestroy(start));
  CHECK_CUDA(cudaEventDestroy(stop));
  std::sort(times.begin(), times.end());
  return times[times.size() / 2];
}

template <typename Launch>
double MedianMicroseconds(Launch launch) {
  return MedianMicroseconds(launch, [] {});
}

/**
 * Evicts the L2 cache (writes a buffer larger than any L2 so far, 512 MB), so that a timed kernel
 * reads from DRAM: pass it as the `before` of MedianMicroseconds for small inputs.
 */
inline void FlushL2() {
  static Buffer<char> scratch(size_t(512) << 20);
  CHECK_CUDA(cudaMemsetAsync(scratch.ptr, 0, scratch.count));
}

/** Device-to-device copy bandwidth of this GPU in GB/s (read + written bytes), 256 MB copies. */
inline double CopyBandwidthGBs() {
  const size_t bytes = size_t(256) << 20;
  Buffer<char> a(bytes), b(bytes);
  CHECK_CUDA(cudaMemset(a.ptr, 1, bytes));
  const double us = MedianMicroseconds(
      [&] { CHECK_CUDA(cudaMemcpyAsync(b.ptr, a.ptr, bytes, cudaMemcpyDeviceToDevice)); });
  return 2.0 * bytes / (us * 1e3);
}

/** Prints the GPU and its copy bandwidth; returns the bandwidth. */
inline double PrintDevice() {
  int device = 0;
  CHECK_CUDA(cudaGetDevice(&device));
  cudaDeviceProp prop;
  CHECK_CUDA(cudaGetDeviceProperties(&prop, device));
  const double bw = CopyBandwidthGBs();
  std::printf("GPU %s (sm_%d%d, %d SMs), copy bandwidth %.0f GB/s\n", prop.name, prop.major,
              prop.minor, prop.multiProcessorCount, bw);
  return bw;
}

/** One result line: time, throughput, bandwidth from `bytes` moved, and % of the copy bandwidth. */
inline void Report(const char *name, double us, double factors, double bytes, double copy_bw) {
  const double gbs = bytes / (us * 1e3);
  std::printf("BENCH %-44s %10.1f us %9.1f Mfactors/s %8.1f GB/s %5.0f%% of copy\n", name, us,
              factors / us, gbs, 100.0 * gbs / copy_bw);
}

}  // namespace bench
