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

#pragma once

/**
 * @file constrained_kernels.cuh
 * @brief Launch helpers and per-subproblem device reductions shared by the
 * constrained minimizers (AugmentedLagrangianMinimizer,
 * SequentialQuadraticMinimizer, ConstraintRows, InteriorPointQp). Internal,
 * not installed.
 */

#include <cuda_runtime.h>

#include <cstddef>

#include "cunls/common/helper.h"

namespace cunls {
namespace constrained_kernels {

/** @brief Threads per block of every constrained-minimizer kernel. */
constexpr int kThreads = 256;

/** @brief Full warp lane mask of the warp reductions. */
constexpr unsigned kFullMask = 0xffffffffu;

/** @brief Blocks of kThreads covering `n` threads. */
inline unsigned Blocks(size_t n) { return static_cast<unsigned>((n + kThreads - 1) / kThreads); }

/** @brief Subproblem of entry `i` by `map` (one entry per index), or 0 without a map. */
__device__ __forceinline__ int ProblemOf(const int *map, size_t i) {
  return map != nullptr ? map[i] : 0;
}

/** @brief Atomic max of a non-negative float (IEEE order equals int order for v >= 0). */
__device__ __forceinline__ void AtomicMaxNonNegative(float *address, float v) {
  atomicMax(reinterpret_cast<int *>(address), __float_as_int(fmaxf(v, 0.f)));
}

/** @brief Atomic min of a non-negative float. */
__device__ __forceinline__ void AtomicMinNonNegative(float *address, float v) {
  atomicMin(reinterpret_cast<int *>(address), __float_as_int(fmaxf(v, 0.f)));
}

/**
 * @brief Per-subproblem accumulation, called by every lane of a full warp:
 * lane i adds v into array[p] with `op` (p < 0: nothing). A subproblem's rows
 * are contiguous, so a warp usually holds one subproblem: it reduces with
 * shuffles and issues one atomic instead of 32 on the same address. Mixed
 * warps fall back to one atomic per lane.
 */
template <typename Op, typename Atomic>
__device__ __forceinline__ void WarpAccumulate(float *array, int p, float v, float identity, Op op,
                                               Atomic atomic) {
  const unsigned valid = __ballot_sync(kFullMask, p >= 0);
  if (valid == 0) {
    return;
  }
  const int leader = __ffs(valid) - 1;
  const int target = __shfl_sync(kFullMask, p, leader);
  if (__all_sync(kFullMask, p < 0 || p == target)) {
    float r = p >= 0 ? v : identity;
    for (int o = 16; o > 0; o >>= 1) {
      r = op(r, __shfl_xor_sync(kFullMask, r, o));
    }
    if ((threadIdx.x & 31) == leader) {
      atomic(array + target, r);
    }
  } else if (p >= 0) {
    atomic(array + p, v);
  }
}

/** @brief WarpAccumulate of a sum. */
__device__ __forceinline__ void WarpAdd(float *array, int p, float v) {
  WarpAccumulate(
      array, p, v, 0.f, [](float a, float b) { return a + b; },
      [](float *address, float x) {
        if (x != 0.f) {
          atomicAdd(address, x);
        }
      });
}

/** @brief WarpAccumulate of the largest non-negative value. */
__device__ __forceinline__ void WarpMaxNonNegative(float *array, int p, float v) {
  WarpAccumulate(
      array, p, v, 0.f, [](float a, float b) { return fmaxf(a, b); },
      [](float *address, float x) {
        if (x > 0.f) {
          AtomicMaxNonNegative(address, x);
        }
      });
}

/** @brief WarpAccumulate of the smallest value in [0, 1] (1: no limit). */
__device__ __forceinline__ void WarpMinStep(float *array, int p, float v) {
  WarpAccumulate(
      array, p, v, 1.f, [](float a, float b) { return fminf(a, b); },
      [](float *address, float x) {
        if (x < 1.f) {
          AtomicMinNonNegative(address, x);
        }
      });
}

/** @brief x[i] = value for i < n. */
template <typename T>
__global__ void fill_kernel(T *x, size_t n, T value) {
  const size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (i < n) {
    x[i] = value;
  }
}

/** @brief Sets the `n` entries of `x` to `value` on `stream` (asynchronous). */
template <typename T>
void Fill(cudaStream_t stream, T *x, size_t n, T value) {
  if (n == 0) {
    return;
  }
  fill_kernel<T><<<Blocks(n), kThreads, 0, stream>>>(x, n, value);
  THROW_ON_CUDA_ERROR(cudaGetLastError());
}

/** @brief Sets the `n` floats of `x` to 0 on `stream` (asynchronous). */
inline void Zero(cudaStream_t stream, float *x, size_t n) {
  if (n > 0) {
    THROW_ON_CUDA_ERROR(cudaMemsetAsync(x, 0, n * sizeof(float), stream));
  }
}

}  // namespace constrained_kernels
}  // namespace cunls
