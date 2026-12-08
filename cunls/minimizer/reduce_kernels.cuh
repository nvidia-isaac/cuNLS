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

/**
 * @file reduce_kernels.cuh
 * @brief Sums and dot products of float arrays into device memory (two passes, no
 * host synchronization, deterministic order), for step control that never waits for the host.
 * `partials` is scratch of PartialCount(n) floats. Each function returns a Status.
 */

#pragma once

#include <cuda_runtime.h>

#include <cstddef>

#include "cunls/common/kernel_status.h"

namespace cunls {
namespace kernels {
namespace reduce {
namespace detail {

constexpr int kReduceBlockSize = 256;
constexpr int kWarpSize = 32;

__device__ __forceinline__ float warp_reduce_sum(float val) {
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xFFFFFFFF, val, offset);
  }
  return val;
}

// ---------------------------------------------------------------------------
// Pass 1: each block reduces a tile of the input into a single partial sum.
// Three modes are supported via template parameter:
//   Mode=0 : sum          input[i]
//   Mode=1 : dot-product  a[i]*b[i]
//   Mode=2 : weighted dot a[i]*w[i]*b[i]
// ---------------------------------------------------------------------------
template <int Mode>
__global__ void reduce_pass1_kernel(const float *__restrict__ a, const float *__restrict__ b,
                                    const float *__restrict__ w, size_t n,
                                    float *__restrict__ partials) {
  __shared__ float smem[kReduceBlockSize / kWarpSize];

  int tid = threadIdx.x;
  // Wide indices: the grid is capped, so a long input takes many strides past INT_MAX.
  const size_t gid = static_cast<size_t>(blockIdx.x) * kReduceBlockSize + tid;
  const size_t stride = static_cast<size_t>(gridDim.x) * kReduceBlockSize;

  float sum = 0.0f;
  for (size_t i = gid; i < n; i += stride) {
    if constexpr (Mode == 0) {
      sum += a[i];
    } else if constexpr (Mode == 1) {
      sum += a[i] * b[i];
    } else {
      sum += a[i] * w[i] * b[i];
    }
  }

  sum = warp_reduce_sum(sum);

  int lane = tid & (kWarpSize - 1);
  int warp_id = tid / kWarpSize;
  if (lane == 0) {
    smem[warp_id] = sum;
  }
  __syncthreads();

  // The whole of warp 0 reduces the per-warp sums: warp_reduce_sum shuffles with a full mask, so
  // every lane of the warp must take part (lanes past the warp count add zero).
  constexpr int num_warps = kReduceBlockSize / kWarpSize;
  static_assert(num_warps <= kWarpSize, "the per-warp sums must fit in one warp");
  if (warp_id == 0) {
    sum = lane < num_warps ? smem[lane] : 0.0f;
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
      partials[blockIdx.x] = sum;
    }
  }
}

// ---------------------------------------------------------------------------
// Pass 2: reduce the partial sums from pass 1 into a single scalar.
// Launched with 1 block.
// ---------------------------------------------------------------------------
template <int kUnused = 0>
__global__ void reduce_pass2_kernel(const float *__restrict__ partials, int num_partials,
                                    float *__restrict__ output) {
  __shared__ float smem[kReduceBlockSize / kWarpSize];

  int tid = threadIdx.x;
  float sum = 0.0f;
  for (int i = tid; i < num_partials; i += kReduceBlockSize) {
    sum += partials[i];
  }

  sum = warp_reduce_sum(sum);

  int lane = tid & (kWarpSize - 1);
  int warp_id = tid / kWarpSize;
  if (lane == 0) {
    smem[warp_id] = sum;
  }
  __syncthreads();

  // The whole of warp 0 reduces the per-warp sums: warp_reduce_sum shuffles with a full mask, so
  // every lane of the warp must take part (lanes past the warp count add zero).
  constexpr int num_warps = kReduceBlockSize / kWarpSize;
  static_assert(num_warps <= kWarpSize, "the per-warp sums must fit in one warp");
  if (warp_id == 0) {
    sum = lane < num_warps ? smem[lane] : 0.0f;
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
      *output = sum;
    }
  }
}

inline int ComputeGridSize(size_t n) {
  int blocks = static_cast<int>((n + kReduceBlockSize - 1) / kReduceBlockSize);
  constexpr int kMaxBlocks = 1024;
  return blocks < kMaxBlocks ? blocks : kMaxBlocks;
}

template <int Mode>
Status LaunchReduction(cudaStream_t stream, const float *a, const float *b, const float *w,
                       size_t n, float *d_output, float *d_partials) {
  if (n == 0) {
    return cunls::kernels::detail::Check(cudaMemsetAsync(d_output, 0, sizeof(float), stream));
  }
  const int grid = ComputeGridSize(n);
  reduce_pass1_kernel<Mode><<<grid, kReduceBlockSize, 0, stream>>>(a, b, w, n, d_partials);
  CUNLS_KERNELS_CUDA(cudaPeekAtLastError());
  reduce_pass2_kernel<><<<1, kReduceBlockSize, 0, stream>>>(d_partials, grid, d_output);
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

}  // namespace detail

/** @brief Floats of the `partials` scratch for n inputs. */
inline size_t PartialCount(size_t n) { return static_cast<size_t>(detail::ComputeGridSize(n)); }

/** @brief *output = sum of input[0, n). */
inline Status Sum(const float *input, size_t n, float *output, float *partials,
                  cudaStream_t stream) {
  return detail::LaunchReduction<0>(stream, input, nullptr, nullptr, n, output, partials);
}

/** @brief *output = a · b. */
inline Status Dot(const float *a, const float *b, size_t n, float *output, float *partials,
                  cudaStream_t stream) {
  return detail::LaunchReduction<1>(stream, a, b, nullptr, n, output, partials);
}

/** @brief *output = sum a_i w_i b_i. */
inline Status WeightedDot(const float *a, const float *w, const float *b, size_t n, float *output,
                          float *partials, cudaStream_t stream) {
  // Mode 2 forms a[i] * (its b)[i] * (its w)[i] = a[i] * w[i] * b[i].
  return detail::LaunchReduction<2>(stream, a, w, b, n, output, partials);
}

}  // namespace reduce
}  // namespace kernels
}  // namespace cunls
