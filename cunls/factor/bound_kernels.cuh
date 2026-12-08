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
 * @file bound_kernels.cuh
 * @brief Constraint rows on vector states (half-spaces: cuNLSDx's
 * cunlsdx/factor/bound.cuh). Each function evaluates the items of `items`
 * (cunls/factor/factor_items.h; residuals are the constraint values) on `stream` without host
 * synchronization and returns a Status. No scratch.
 */

#pragma once

#include <cuda_runtime.h>

#include <cstddef>

#include "cunls/common/kernel_status.h"
#include "cunls/factor/factor_items.h"
#include "cunlsdx/factor/bound.cuh"

namespace cunls {
namespace kernels {
namespace dx = ::cunlsdx;
namespace factor {

namespace detail {

constexpr int kBoundBlock = 256;

// One thread per (item, component) i, for coalesced stores: writes the upper row i and the lower
// row dim + i of the item, and their Jacobian rows (±e_i). The math is cuNLSDx's
// BoxBoundLinearize, spread over the components.
template <int kUnused = 0>
__global__ void BoundKernel(const float *lower, const float *upper,
                            float const *const *state_pointers, float *values, float *jacobians,
                            int dim, size_t total, const int *factor_ids, int num_factors) {
  const size_t idx = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (idx >= total) {
    return;
  }
  const FactorItems items{0, num_factors, factor_ids, state_pointers, values, jacobians};
  const int item = static_cast<int>(idx / dim);
  const int i = static_cast<int>(idx % dim);
  const float x = state_pointers[item][i];
  const size_t bound = static_cast<size_t>(items.Factor(item)) * dim + i;
  const size_t row_upper = static_cast<size_t>(item) * 2 * dim + i;
  const size_t row_lower = row_upper + dim;
  values[row_upper] = x - upper[bound];
  values[row_lower] = lower[bound] - x;
  if (jacobians != nullptr) {
    float *ju = jacobians + row_upper * dim;
    float *jl = jacobians + row_lower * dim;
    for (int c = 0; c < dim; ++c) {
      ju[c] = c == i ? 1.f : 0.f;
      jl[c] = c == i ? -1.f : 0.f;
    }
  }
}

// One thread per item: r = a^T x - b, J = a^T.
template <int kUnused = 0>
__global__ void HalfspaceKernel(const float *normals, const float *offsets,
                                float const *const *state_pointers, float *residuals,
                                float *jacobians, int dim, size_t num_items, const int *factor_ids,
                                int num_factors) {
  const size_t item = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (item >= num_items) {
    return;
  }
  const FactorItems items{0, num_factors, factor_ids, state_pointers, residuals, jacobians};
  const int f = items.Factor(static_cast<int>(item));
  dx::factor::HalfspaceLinearize(state_pointers[item], normals + static_cast<size_t>(f) * dim,
                                 offsets[f], dim, residuals + item,
                                 jacobians != nullptr ? jacobians + item * dim : nullptr);
}

}  // namespace detail

/**
 * @brief Box bounds of a dim-vector state: 2 dim rows per item, x - upper then lower - x
 * (each <= 0 when feasible), Jacobian 2 dim x dim.
 * @param lower, upper dim floats per factor.
 */
inline Status LinearizeBound(const FactorItems &items, const float *lower, const float *upper,
                             int dim, cudaStream_t stream) {
  if (items.num_items <= 0 || dim <= 0) {
    return Status::kSuccess;
  }
  const size_t total = static_cast<size_t>(items.num_items) * dim;
  detail::BoundKernel<>
      <<<cunls::kernels::detail::GridSize(total, detail::kBoundBlock), detail::kBoundBlock, 0,
         stream>>>(lower, upper, items.state_pointers, items.residuals, items.jacobians, dim, total,
                   items.factor_ids, items.num_factors);
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

/**
 * @brief Half-spaces of a dim-vector state: one row per item, aᵀ x - b, Jacobian aᵀ.
 * @param normals a, dim floats per factor.
 * @param offsets b, one float per factor.
 */
inline Status LinearizeHalfspace(const FactorItems &items, const float *normals,
                                 const float *offsets, int dim, cudaStream_t stream) {
  if (items.num_items <= 0) {
    return Status::kSuccess;
  }
  const size_t num_items = static_cast<size_t>(items.num_items);
  detail::HalfspaceKernel<>
      <<<cunls::kernels::detail::GridSize(num_items, detail::kBoundBlock), detail::kBoundBlock, 0,
         stream>>>(normals, offsets, items.state_pointers, items.residuals, items.jacobians, dim,
                   num_items, items.factor_ids, items.num_factors);
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

}  // namespace factor
}  // namespace kernels
}  // namespace cunls
