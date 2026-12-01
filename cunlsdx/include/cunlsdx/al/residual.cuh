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
 * @file residual.cuh
 * @brief The augmented-Lagrangian residual of a constraint row: √ρ (c + λ/ρ), an
 * inactive inequality row zeroed. Device code only: compiles with NVRTC.
 */

#pragma once

#include "cunlsdx/core/items.h"

namespace cunlsdx {
namespace al {

/**
 * Augmented-Lagrangian row `idx` (item idx / rows, row idx % rows) of a constraint c with
 * multiplier λ and penalty ρ of the item's factor: z = scale c + λ/ρ, written over c as
 * √ρ z, its Jacobian row scaled by scale √ρ; an inequality row with z <= 0 is inactive and
 * becomes zero (with its Jacobian row). items.residuals holds c (rows per item),
 * items.jacobians the rows' Jacobians (pitch columns each) or null; `multipliers` has rows
 * floats per factor, `penalties` one per factor.
 */
__device__ __forceinline__ void AugmentedLagrangianRow(const FactorItems &items, int rows,
                                                       int pitch, bool inequality, float scale,
                                                       const float *multipliers,
                                                       const float *penalties, size_t idx) {
  float *values = items.residuals;
  float *jacobians = items.jacobians;
  const int item = static_cast<int>(idx / rows);
  const int row = static_cast<int>(idx % rows);
  const int f = items.Factor(item);
  const float rho = penalties[f];
  const float sqrt_rho = sqrtf(rho);
  // z = c + λ/ρ; an inactive inequality row (z <= 0) contributes nothing.
  const float z = scale * values[idx] + multipliers[static_cast<size_t>(f) * rows + row] / rho;
  const bool active = !inequality || z > 0.f;
  values[idx] = active ? sqrt_rho * z : 0.f;
  if (jacobians != nullptr) {
    const float w = active ? scale * sqrt_rho : 0.f;
    float *j = jacobians + idx * pitch;
    for (int c = 0; c < pitch; ++c) j[c] *= w;
  }
}

/**
 * The augmented-Lagrangian residual of one item, in place: its m constraint values c become
 * √ρ z with z = scale c + λ/ρ (λ: the item's m multipliers, ρ its penalty), and its Jacobian
 * (m x cols, row-major, or null) is scaled by scale √ρ; an inequality row (c <= 0) with z <= 0 is
 * inactive and becomes zero, with its Jacobian row. The per-row math of AugmentedLagrangianRow.
 */
__device__ inline void AugmentedLagrangianItem(float *c, float *J, int m, int cols,
                                               const float *lambda, float rho, float scale,
                                               bool inequality) {
  const float sqrt_rho = sqrtf(rho);
  for (int i = 0; i < m; ++i) {
    const float z = scale * c[i] + lambda[i] / rho;
    const bool active = !inequality || z > 0.f;
    c[i] = active ? sqrt_rho * z : 0.f;
    if (J != nullptr) {
      const float w = active ? scale * sqrt_rho : 0.f;
      for (int k = 0; k < cols; ++k) J[i * cols + k] *= w;
    }
  }
}

}  // namespace al
}  // namespace cunlsdx
