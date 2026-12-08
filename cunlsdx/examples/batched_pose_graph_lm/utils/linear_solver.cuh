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

// The linear solver: the engine's choice, not part of cuNLSDx.
//
// cuNLSDx builds the normal equations and judges the step, but does not solve (H + λD) δ = -g:
// the right solver depends on the size and structure of H. These systems are small and dense
// (21 x 21), so a block per problem solves its own in shared memory. Two options:
//
//   * cuSolverDx's posv (MathDx), when built with -DCUNLSDX_MATHDX_DIR=<MathDx install>;
//   * otherwise a small Cholesky factorization written out below, with no dependency.
//
// For large sparse systems see docs/tutorials/05_sparse_systems.md (cuDSS, cuSPARSE).

#pragma once

#ifdef CUNLSDX_EXAMPLE_CUSOLVERDX
#include <cusolverdx.hpp>
constexpr const char *kSolverName = "cuSolverDx posv";
#else
constexpr const char *kSolverName = "built-in Cholesky";
#endif

/**
 * Solves A δ = b with the whole block of `Threads` threads, for a symmetric positive definite
 * N x N matrix A in shared memory (row- or column-major: it is symmetric). A is overwritten by its
 * Cholesky factor, b by δ. Returns false if A is not positive definite; then b is garbage.
 */
template <int N, int Threads>
__device__ bool SolveSpd(float *A, float *b) {
#ifdef CUNLSDX_EXAMPLE_CUSOLVERDX
#ifdef __CUDA_ARCH__  // the device pass: the solver is specialized for the target GPU
  using namespace cusolverdx;
  using Posv = decltype(Size<N, N, 1>() + Precision<float>() + Type<type::real>() +
                        Function<function::posv>() + FillMode<fill_mode::lower>() +
                        Arrangement<arrangement::col_major>() + SM<__CUDA_ARCH__>() + Block() +
                        BlockDim<Threads>());
  __shared__ int info;
  Posv().execute(A, N, b, N, &info);
  __syncthreads();
  return info == 0;
#else
  return false;
#endif
#else
  // Right-looking Cholesky A = L Lᵀ on the lower triangle (column-major), then L y = b and
  // Lᵀ δ = y. Simple rather than fast: one column at a time, the triangular solves on one thread.
  __shared__ int failed;
  if (threadIdx.x == 0) {
    failed = 0;
  }
  for (int k = 0; k < N; ++k) {
    if (threadIdx.x == 0) {
      if (!(A[k * N + k] > 0.f)) {
        failed = 1;
      }
      A[k * N + k] = sqrtf(A[k * N + k]);
    }
    __syncthreads();
    for (int i = k + 1 + threadIdx.x; i < N; i += blockDim.x) {
      A[k * N + i] /= A[k * N + k];
    }
    __syncthreads();
    for (int idx = threadIdx.x; idx < N * N; idx += blockDim.x) {
      const int j = idx / N, i = idx % N;  // column j, row i
      if (j > k && i >= j) {
        A[j * N + i] -= A[k * N + i] * A[k * N + j];
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    for (int i = 0; i < N; ++i) {  // L y = b
      float s = b[i];
      for (int j = 0; j < i; ++j) {
        s -= A[j * N + i] * b[j];
      }
      b[i] = s / A[i * N + i];
    }
    for (int i = N - 1; i >= 0; --i) {  // Lᵀ δ = y
      float s = b[i];
      for (int j = i + 1; j < N; ++j) {
        s -= A[i * N + j] * b[j];
      }
      b[i] = s / A[i * N + i];
    }
  }
  __syncthreads();
  return failed == 0;
#endif
}
