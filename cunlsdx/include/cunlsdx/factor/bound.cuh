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
 * @file bound.cuh
 * @brief Constraint rows on vector states, box bounds (lower <= x <= upper as
 * x - upper <= 0 and lower - x <= 0) and half-spaces (aᵀ x - b). Device code only: compiles
 * with NVRTC.
 */

#pragma once

#include "cunlsdx/core/items.h"

namespace cunlsdx {
namespace factor {

/**
 * Box bound, component `idx` (item idx / dim, component i = idx % dim): writes the item's upper
 * row i, x_i - upper_i, and lower row dim + i, lower_i - x_i, and their Jacobian rows (±e_i;
 * 2 dim x dim per item). `lower` and `upper` have dim floats per factor.
 */
__device__ __forceinline__ void BoundComponent(const FactorItems &items, const float *lower,
                                               const float *upper, int dim, size_t idx) {
  float *values = items.residuals;
  float *jacobians = items.jacobians;
  const int item = static_cast<int>(idx / dim);
  const int i = static_cast<int>(idx % dim);
  const int f = items.Factor(item);
  const float x = items.state_pointers[item][i];
  const size_t bound = static_cast<size_t>(f) * dim + i;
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

/**
 * Half-space, item `item`: r = aᵀ x - b (one row), J = aᵀ. `normals` has dim floats (a) per
 * factor, `offsets` one (b).
 */
__device__ __forceinline__ void HalfspaceItem(const FactorItems &items, const float *normals,
                                              const float *offsets, int dim, size_t item) {
  const int f = items.Factor(static_cast<int>(item));
  const float *x = items.state_pointers[item];
  const float *a = normals + static_cast<size_t>(f) * dim;
  float r = -offsets[f];
  for (int c = 0; c < dim; ++c) r += a[c] * x[c];
  items.residuals[item] = r;
  if (items.jacobians != nullptr) {
    for (int c = 0; c < dim; ++c) items.jacobians[item * dim + c] = a[c];
  }
}

}  // namespace factor
}  // namespace cunlsdx
