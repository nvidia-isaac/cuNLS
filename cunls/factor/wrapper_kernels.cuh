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
 * @file wrapper_kernels.cuh
 * @brief Factor wrappers that transform another factor's already-evaluated rows
 * in place (device part: cunlsdx/al/residual.cuh): weights, the augmented-Lagrangian
 * rows of a constraint, and constraint scaling. The wrapped factor's evaluation stays the
 * caller's: evaluate it into items.residuals / items.jacobians first, then call these on the
 * same stream. Each function runs on `stream` without host synchronization and returns a
 * Status.
 */

#pragma once

#include <cuda_runtime.h>

#include <cstddef>

#include "cunls/common/kernel_status.h"
#include "cunls/factor/factor_items.h"
#include "cunlsdx/al/residual.cuh"

namespace cunls {
namespace kernels {
namespace dx = ::cunlsdx;
namespace factor {

namespace detail {

constexpr int kWrapperBlock = 256;

template <int kUnused = 0>
__global__ void UniformScaleKernel(float weight, float *data, size_t total_elements) {
  const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < total_elements) {
    data[idx] *= weight;
  }
}

// Scales each item's `stride` consecutive floats by the weight of the item's
// factor (factor_ids[item] or item % num_factors).
template <int kUnused = 0>
__global__ void PerFactorScaleKernel(const float *weights, float *data, size_t stride,
                                     size_t num_items, const int *factor_ids, int num_factors) {
  const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  const size_t total = num_items * stride;
  if (idx < total) {
    const int item = static_cast<int>(idx / stride);
    const FactorItems items{0, num_factors, factor_ids};
    data[idx] *= weights[items.Factor(item)];
  }
}

/**
 * Scales each item's `stride` consecutive floats of `data` by the weight of the
 * item's factor, weights[f], or by `uniform_weight` when weights is null.
 */
inline Status ScaleItems(float uniform_weight, const float *weights, float *data, size_t stride,
                         size_t num_items, const int *factor_ids, size_t num_factors,
                         cudaStream_t stream) {
  const size_t total = num_items * stride;
  if (total == 0) {
    return Status::kSuccess;
  }
  const unsigned num_blocks = cunls::kernels::detail::GridSize(total, kWrapperBlock);
  if (weights == nullptr) {
    UniformScaleKernel<><<<num_blocks, kWrapperBlock, 0, stream>>>(uniform_weight, data, total);
  } else {
    PerFactorScaleKernel<><<<num_blocks, kWrapperBlock, 0, stream>>>(
        weights, data, stride, num_items, factor_ids, static_cast<int>(num_factors));
  }
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

// One thread per constraint row: row idx is row idx % rows of item idx / rows; its multiplier
// and penalty belong to the item's factor. cuNLSDx's ApplyAugmentedLagrangian on that one row.
template <int kUnused = 0>
__global__ void AugmentedLagrangianKernel(bool inequality, float scale, const float *multipliers,
                                          const float *penalties, float *values, float *jacobians,
                                          int rows, int pitch, size_t num_rows_total,
                                          const int *factor_ids, int num_factors) {
  const size_t idx = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (idx >= num_rows_total) {
    return;
  }
  const FactorItems items{0, num_factors, factor_ids, nullptr, values, jacobians};
  const int item = static_cast<int>(idx / rows);
  const int row = static_cast<int>(idx % rows);
  const int factor = items.Factor(item);
  dx::al::ApplyAugmentedLagrangian(
      values + idx, jacobians != nullptr ? jacobians + idx * pitch : nullptr, 1, pitch,
      multipliers + static_cast<size_t>(factor) * rows + row, penalties[factor], scale, inequality);
}

template <int kUnused = 0>
__global__ void ScaleKernel(float scale, float *data, size_t n) {
  const size_t idx = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (idx < n) {
    data[idx] *= scale;
  }
}

template <int kUnused = 0>
__global__ void FillKernel(float value, float *data, size_t n) {
  const size_t idx = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (idx < n) {
    data[idx] = value;
  }
}

}  // namespace detail

/**
 * @brief Weights a factor's evaluated items in place: each item's residual rows (`rows` floats)
 * and then its Jacobian (rows x jacobian_cols floats) times the weight of the item's factor,
 * weights[f], or `uniform_weight` when weights is null. items.residuals and items.jacobians may
 * each be null (skipped).
 */
inline Status WeightFactorItems(const FactorItems &items, size_t rows, size_t jacobian_cols,
                                float uniform_weight, const float *weights, cudaStream_t stream) {
  if (items.num_items <= 0 || items.num_factors <= 0) {
    return Status::kSuccess;
  }
  const size_t n = static_cast<size_t>(items.num_items);
  const size_t num_factors = static_cast<size_t>(items.num_factors);
  if (items.residuals != nullptr) {
    CUNLS_KERNELS_RETURN_IF_ERROR(detail::ScaleItems(uniform_weight, weights, items.residuals, rows,
                                                     n, items.factor_ids, num_factors, stream));
  }
  if (items.jacobians != nullptr) {
    CUNLS_KERNELS_RETURN_IF_ERROR(detail::ScaleItems(uniform_weight, weights, items.jacobians,
                                                     rows * jacobian_cols, n, items.factor_ids,
                                                     num_factors, stream));
  }
  return Status::kSuccess;
}

/**
 * @brief Turns a constraint's evaluated rows into augmented-Lagrangian rows in place
 * (cuNLSDx's ApplyAugmentedLagrangian, a row per thread): items.residuals holds the constraint
 * values c (`rows` per item) and becomes √ρ z, z = scale c + λ/ρ (inactive inequality rows: 0);
 * items.jacobians (rows x jacobian_pitch per item, or null) is scaled to match.
 * @param inequality True for c <= 0 rows, false for c = 0.
 * @param multipliers λ, `rows` floats per factor.
 * @param penalties ρ > 0, one per factor.
 */
inline Status ApplyAugmentedLagrangian(const FactorItems &items, size_t rows, size_t jacobian_pitch,
                                       bool inequality, float scale, const float *multipliers,
                                       const float *penalties, cudaStream_t stream) {
  if (items.num_items <= 0) {
    return Status::kSuccess;
  }
  const size_t total = static_cast<size_t>(items.num_items) * rows;
  if (total == 0) {
    return Status::kSuccess;
  }
  detail::AugmentedLagrangianKernel<>
      <<<cunls::kernels::detail::GridSize(total, detail::kWrapperBlock), detail::kWrapperBlock, 0,
         stream>>>(inequality, scale, multipliers, penalties, items.residuals, items.jacobians,
                   static_cast<int>(rows), static_cast<int>(jacobian_pitch), total,
                   items.factor_ids, items.num_factors);
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

/**
 * @brief Scales constraint values and their Jacobian entries by `scale` in place (nothing to do
 * for scale 1). `jacobians` may be null.
 */
inline Status ScaleConstraintRows(float scale, float *values, size_t num_values, float *jacobians,
                                  size_t num_jacobian_values, cudaStream_t stream) {
  if (scale == 1.f) {
    return Status::kSuccess;
  }
  if (num_values > 0) {
    detail::ScaleKernel<><<<cunls::kernels::detail::GridSize(num_values, detail::kWrapperBlock),
                            detail::kWrapperBlock, 0, stream>>>(scale, values, num_values);
    CUNLS_KERNELS_CUDA(cudaPeekAtLastError());
  }
  if (jacobians != nullptr && num_jacobian_values > 0) {
    detail::ScaleKernel<>
        <<<cunls::kernels::detail::GridSize(num_jacobian_values, detail::kWrapperBlock),
           detail::kWrapperBlock, 0, stream>>>(scale, jacobians, num_jacobian_values);
    CUNLS_KERNELS_CUDA(cudaPeekAtLastError());
  }
  return Status::kSuccess;
}

/** @brief Sets the `n` floats of `data` to `value` (e.g. every penalty ρ of a constraint). */
inline Status FillFloats(float value, float *data, size_t n, cudaStream_t stream) {
  if (n == 0) {
    return Status::kSuccess;
  }
  detail::FillKernel<><<<cunls::kernels::detail::GridSize(n, detail::kWrapperBlock),
                         detail::kWrapperBlock, 0, stream>>>(value, data, n);
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

}  // namespace factor
}  // namespace kernels
}  // namespace cunls
