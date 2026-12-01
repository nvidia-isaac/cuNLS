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

// The IMU factor: the linearization kernels are in cunls/factor/imu_kernels.cuh, on cuNLSDx's
// device functions.

#include <algorithm>
#include <cstddef>
#include <stdexcept>

#include "cunls/common/helper.h"
#include "cunls/factor/imu_factor_batch.h"
#include "cunls/factor/imu_kernels.cuh"

namespace cunls {

namespace {

/** The parameters as cuNLSDx's struct, copied field by field (a value, not a reinterpretation). */
cunlsdx::factor::ImuParameters ToCunlsdx(const ImuParameters &p) {
  cunlsdx::factor::ImuParameters dx;
  for (int k = 0; k < 3; ++k) dx.gravity[k] = p.gravity[k];
  dx.gyro_noise_density = p.gyro_noise_density;
  dx.accel_noise_density = p.accel_noise_density;
  dx.integration_noise_density = p.integration_noise_density;
  dx.gyro_bias_random_walk = p.gyro_bias_random_walk;
  dx.accel_bias_random_walk = p.accel_bias_random_walk;
  for (int k = 0; k < 16; ++k) dx.body_from_imu[k] = p.body_from_imu[k];
  return dx;
}

}  // namespace

ImuFactorBatch::ImuFactorBatch(const float *imu_samples, const int *sample_offsets,
                               size_t num_samples, const ImuParameters &parameters, size_t capacity)
    : SizedFactorBatch(capacity),
      imu_samples_(imu_samples),
      sample_offsets_(sample_offsets),
      num_samples_(num_samples),
      parameters_(parameters) {
  if (imu_samples_ == nullptr || sample_offsets_ == nullptr) {
    throw std::invalid_argument("ImuFactorBatch: imu_samples and sample_offsets must not be null");
  }
  const ImuParameters &p = parameters_;
  if (!(p.gyro_noise_density > 0.f) || !(p.accel_noise_density > 0.f) ||
      !(p.integration_noise_density > 0.f) || !(p.gyro_bias_random_walk > 0.f) ||
      !(p.accel_bias_random_walk > 0.f)) {
    throw std::invalid_argument("ImuFactorBatch: noise densities must be positive");
  }
}

bool ImuFactorBatch::Evaluate(float *residuals, float *jacobians,
                              float const *const *state_pointers, cudaStream_t stream,
                              const int *factor_ids, size_t num_factor_ids) const {
  const size_t num_factors = NumActiveFactors();
  const size_t num_items = num_factor_ids == 0 ? num_factors : num_factor_ids;
  if (num_items == 0 || num_factors == 0) return true;
  int group_size = 1;
  THROW_ON_KERNEL_ERROR(cunls::kernels::factor::ImuGroupSize(
      num_factors, num_samples_ / std::max<size_t>(1, Capacity()), &group_size));
  const cunlsdx::FactorItems items{static_cast<int>(num_items),
                                   static_cast<int>(num_factors),
                                   factor_ids,
                                   state_pointers,
                                   residuals,
                                   jacobians};
  THROW_ON_KERNEL_ERROR(cunls::kernels::factor::LinearizeImu(
      items, imu_samples_, sample_offsets_, ToCunlsdx(parameters_), group_size, stream));
  return true;
}

}  // namespace cunls
