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

// The joint-axis factors: the linearization kernels are in cunls/factor/joint_axis_kernels.cuh, on
// cuNLSDx's device functions.

#include <stdexcept>

#include "cunls/common/helper.h"
#include "cunls/factor/joint_axis_kernels.cuh"
#include "cunls/factor/se3_joint_axis_factor_batch.h"

namespace cunls {

namespace {

/** The items of one Evaluate call (num_factor_ids == 0: one item per active factor). */
cunlsdx::FactorItems Items(float *residuals, float *jacobians, float const *const *state_pointers,
                           const int *factor_ids, size_t num_factor_ids, size_t num_factors) {
  const size_t n = num_factor_ids == 0 ? num_factors : num_factor_ids;
  return {static_cast<int>(n), static_cast<int>(num_factors),
          factor_ids,          state_pointers,
          residuals,           jacobians};
}

}  // namespace

SE3AxisAlignmentFactorBatch::SE3AxisAlignmentFactorBatch(const float *axes, size_t capacity)
    : SizedFactorBatch(capacity), axes_(axes) {
  if (axes == nullptr) {
    throw std::invalid_argument(
        "SE3AxisAlignmentFactorBatch: axes is null (expected a device array of 3 floats per "
        "factor). Fix: pass the axis of every factor.");
  }
}

bool SE3AxisAlignmentFactorBatch::Evaluate(float *residuals, float *jacobians,
                                           float const *const *state_pointers, cudaStream_t stream,
                                           const int *factor_ids, size_t num_factor_ids) const {
  const cunlsdx::FactorItems items =
      Items(residuals, jacobians, state_pointers, factor_ids, num_factor_ids, NumActiveFactors());
  THROW_ON_KERNEL_ERROR(cunls::kernels::factor::LinearizeSE3AxisAlignment(items, axes_, stream));
  return true;
}

SE3AxisOffsetFactorBatch::SE3AxisOffsetFactorBatch(const float *axes, size_t capacity)
    : SizedFactorBatch(capacity), axes_(axes) {
  if (axes == nullptr) {
    throw std::invalid_argument(
        "SE3AxisOffsetFactorBatch: axes is null (expected a device array of 3 floats per "
        "factor). Fix: pass the axis of every factor.");
  }
}

bool SE3AxisOffsetFactorBatch::Evaluate(float *residuals, float *jacobians,
                                        float const *const *state_pointers, cudaStream_t stream,
                                        const int *factor_ids, size_t num_factor_ids) const {
  const cunlsdx::FactorItems items =
      Items(residuals, jacobians, state_pointers, factor_ids, num_factor_ids, NumActiveFactors());
  THROW_ON_KERNEL_ERROR(cunls::kernels::factor::LinearizeSE3AxisOffset(items, axes_, stream));
  return true;
}

}  // namespace cunls
