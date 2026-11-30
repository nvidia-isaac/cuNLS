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

// The dynamics factor: the linearization kernels are in cunls/factor/dynamics/dynamics_kernels.cuh,
// on cuNLSDx's device functions.

#include <stdexcept>

#include "cunls/common/helper.h"
#include "cunls/factor/dynamics/dynamics_kernels.cuh"
#include "cunls/factor/dynamics/se3_differential_drive_factor_batch.h"

namespace cunls {

SE3DifferentialDriveFactorBatch::SE3DifferentialDriveFactorBatch(const float *time_steps,
                                                                 float wheel_radius,
                                                                 float track_width, size_t capacity)
    : SizedFactorBatch(capacity),
      time_steps_(time_steps),
      wheel_radius_(wheel_radius),
      track_width_(track_width) {
  if (time_steps_ == nullptr) {
    throw std::invalid_argument("SE3DifferentialDriveFactorBatch: time_steps must not be null");
  }
  if (!(wheel_radius_ > 0.f) || !(track_width_ > 0.f)) {
    throw std::invalid_argument(
        "SE3DifferentialDriveFactorBatch: wheel_radius and track_width must be positive");
  }
}

bool SE3DifferentialDriveFactorBatch::Evaluate(float *residuals, float *jacobians,
                                               float const *const *state_pointers,
                                               cudaStream_t stream, const int *factor_ids,
                                               size_t num_factor_ids) const {
  const size_t num_factors = NumActiveFactors();
  const size_t num_items = num_factor_ids == 0 ? num_factors : num_factor_ids;
  if (num_items == 0 || num_factors == 0) return true;
  const cunlsdx::FactorItems items{static_cast<int>(num_items),
                                   static_cast<int>(num_factors),
                                   factor_ids,
                                   state_pointers,
                                   residuals,
                                   jacobians};
  THROW_ON_KERNEL_ERROR(cunls::kernels::factor::LinearizeSE3DifferentialDrive(
      items, time_steps_, wheel_radius_, track_width_, stream));
  return true;
}

}  // namespace cunls
