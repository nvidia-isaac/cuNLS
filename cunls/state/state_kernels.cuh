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
 * @file state_kernels.cuh
 * @brief The manifold update x ⊞ δ of n states stored one after another (ambient
 * floats each) with tangents one after another, one thread per state, on `stream` without host
 * synchronization. Each function returns a Status; `x` and `result` may not overlap.
 */

#pragma once

#include <cuda_runtime.h>

#include <climits>
#include <cstddef>

#include "cunls/common/kernel_status.h"
#include "cunls/math/lie_batch.cuh"
#include "cunlsdx/manifold/plus.cuh"

namespace cunls {
namespace kernels {
namespace dx = ::cunlsdx;
namespace state {
namespace detail {

constexpr int kStateBlock = 256;

template <int kUnused = 0>
__global__ void VectorPlusKernel(const float *x, const float *delta, float *x_plus_delta,
                                 int num_params, int dim, const float *lower, const float *upper,
                                 size_t bound_values) {
  int tid = threadIdx.x + blockIdx.x * blockDim.x;
  if (tid < num_params) {
    const size_t offset = static_cast<size_t>(tid) * dim;  // num_params * dim can exceed INT_MAX
    dx::manifold::VectorPlus(x + offset, delta + offset, x_plus_delta + offset, tid, dim, lower,
                             upper, bound_values);
  }
}

/** One thread per state: Plus (one of the device-part updates) at ambient / tangent strides. */
template <void (*Plus)(const float *, const float *, float *), int kAmbient, int kTangent>
__global__ void PlusKernel(const float *__restrict__ x, const float *__restrict__ delta,
                           float *__restrict__ result, int n) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= n) {
    return;
  }
  const size_t k = static_cast<size_t>(tid);
  Plus(x + k * kAmbient, delta + k * kTangent, result + k * kAmbient);
}

template <void (*Plus)(const float *, const float *, float *), int kAmbient, int kTangent>
Status Launch(const float *x, const float *delta, float *result, size_t num_states,
              cudaStream_t stream) {
  if (num_states == 0) {
    return Status::kSuccess;
  }
  if (num_states > static_cast<size_t>(INT_MAX)) {
    return Status::kInvalidValue;  // grid of int states
  }
  const unsigned grid = cunls::kernels::detail::GridSize(num_states, kStateBlock);
  PlusKernel<Plus, kAmbient, kTangent>
      <<<grid, kStateBlock, 0, stream>>>(x, delta, result, static_cast<int>(num_states));
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

}  // namespace detail

/**
 * @brief Vectors of `dim` components: result = x + δ, clamped to [lower, upper] in every
 * component δ moves when `bound_values` > 0 (bound k of component (state, i) is
 * (state * dim + i) % bound_values).
 */
inline Status PlusVector(const float *x, const float *delta, float *result, size_t num_states,
                         int dim, cudaStream_t stream, const float *lower = nullptr,
                         const float *upper = nullptr, size_t bound_values = 0) {
  if (num_states == 0) {
    return Status::kSuccess;
  }
  if (num_states > static_cast<size_t>(INT_MAX)) {
    return Status::kInvalidValue;  // int states
  }
  const unsigned grid = cunls::kernels::detail::GridSize(num_states, detail::kStateBlock);
  detail::VectorPlusKernel<><<<grid, detail::kStateBlock, 0, stream>>>(
      x, delta, result, static_cast<int>(num_states), dim, bound_values > 0 ? lower : nullptr,
      upper, bound_values);
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

/** @brief SO(2): 2 x 2 rotations, tangent θ. */
inline Status PlusSO2(const float *x, const float *delta, float *result, size_t n,
                      cudaStream_t stream) {
  return detail::Launch<dx::manifold::SO2Plus, 4, 1>(x, delta, result, n, stream);
}

/** @brief SO(3): 3 x 3 rotations, tangent φ. */
inline Status PlusSO3(const float *x, const float *delta, float *result, size_t n,
                      cudaStream_t stream) {
  return detail::Launch<dx::manifold::SO3Plus, 9, 3>(x, delta, result, n, stream);
}

/** @brief SE(2): 3 x 3 transforms, tangent [v_x, v_y, θ]. */
inline Status PlusSE2(const float *x, const float *delta, float *result, size_t n,
                      cudaStream_t stream) {
  return detail::Launch<dx::manifold::SE2Plus, 9, 3>(x, delta, result, n, stream);
}

/** @brief SE(3): 4 x 4 transforms, tangent [φ, ρ]. */
inline Status PlusSE3(const float *x, const float *delta, float *result, size_t n,
                      cudaStream_t stream) {
  return detail::Launch<dx::manifold::SE3Plus, 16, 6>(x, delta, result, n, stream);
}

/** @brief Sim(2): 3 x 3, tangent [u, θ, λ]. */
inline Status PlusSim2(const float *x, const float *delta, float *result, size_t n,
                       cudaStream_t stream) {
  return detail::Launch<dx::manifold::Sim2Plus, 9, 4>(x, delta, result, n, stream);
}

/** @brief Sim(3): 4 x 4, tangent [w, u, λ]. */
inline Status PlusSim3(const float *x, const float *delta, float *result, size_t n,
                       cudaStream_t stream) {
  return detail::Launch<dx::manifold::Sim3Plus, 16, 7>(x, delta, result, n, stream);
}

/**
 * @brief SL(4): 4 x 4 of determinant 1, tangent in R^15. Needs scratch: `twists` (15 n floats)
 * and `exp_delta` (16 n floats).
 */
inline Status PlusSL4(const float *x, const float *delta, float *result, size_t n, float *twists,
                      float *exp_delta, cudaStream_t stream) {
  if (n == 0) {
    return Status::kSuccess;
  }
  if (twists == nullptr || exp_delta == nullptr) {
    return Status::kInvalidValue;
  }
  CUNLS_KERNELS_CUDA(
      cudaMemcpyAsync(twists, delta, n * 15 * sizeof(float), cudaMemcpyDeviceToDevice, stream));
  CUNLS_KERNELS_RETURN_IF_ERROR(lie_batch::ComputeExpSL4(stream, twists, 15, 4, 16, n, exp_delta));
  return detail::Launch<dx::manifold::SL4Multiply, 16, 16>(x, exp_delta, result, n, stream);
}

}  // namespace state
}  // namespace kernels
}  // namespace cunls
