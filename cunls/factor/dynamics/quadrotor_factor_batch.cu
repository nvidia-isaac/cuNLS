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

#include <cstddef>
#include <stdexcept>

#include "cunls/common/helper.h"
#include "cunls/factor/dynamics/dynamics_kernels.cuh"
#include "cunls/factor/dynamics/quadrotor_factor_batch.h"

namespace cunls {

namespace {

// QuadrotorParameters and cuNLSDx's are the same plain struct of floats.
using DxQuadrotorParameters = cunlsdx::factor::QuadrotorParameters;
static_assert(sizeof(QuadrotorParameters) == sizeof(DxQuadrotorParameters));
static_assert(offsetof(QuadrotorParameters, mass) == offsetof(DxQuadrotorParameters, mass));
static_assert(offsetof(QuadrotorParameters, inertia) == offsetof(DxQuadrotorParameters, inertia));
static_assert(offsetof(QuadrotorParameters, arm_length) ==
              offsetof(DxQuadrotorParameters, arm_length));
static_assert(offsetof(QuadrotorParameters, torque_coefficient) ==
              offsetof(DxQuadrotorParameters, torque_coefficient));
static_assert(offsetof(QuadrotorParameters, linear_drag) ==
              offsetof(DxQuadrotorParameters, linear_drag));
static_assert(offsetof(QuadrotorParameters, gravity) == offsetof(DxQuadrotorParameters, gravity));

const DxQuadrotorParameters &ToCunlsdx(const QuadrotorParameters &parameters) {
  return *reinterpret_cast<const DxQuadrotorParameters *>(&parameters);
}

}  // namespace

QuadrotorFactorBatch::QuadrotorFactorBatch(const float *time_steps,
                                           const QuadrotorParameters &parameters, size_t capacity)
    : SizedFactorBatch(capacity), time_steps_(time_steps), parameters_(parameters) {
  if (time_steps_ == nullptr) {
    throw std::invalid_argument("QuadrotorFactorBatch: time_steps must not be null");
  }
  if (!(parameters_.mass > 0.f) || !(parameters_.inertia[0] > 0.f) ||
      !(parameters_.inertia[1] > 0.f) || !(parameters_.inertia[2] > 0.f) ||
      !(parameters_.arm_length > 0.f)) {
    throw std::invalid_argument(
        "QuadrotorFactorBatch: mass, inertia and arm_length must be positive");
  }
}

bool QuadrotorFactorBatch::Evaluate(float *residuals, float *jacobians,
                                    float const *const *state_pointers, cudaStream_t stream,
                                    const int *factor_ids, size_t num_factor_ids) const {
  const size_t num_factors = NumActiveFactors();
  const size_t num_items = num_factor_ids == 0 ? num_factors : num_factor_ids;
  if (num_items == 0 || num_factors == 0) return true;
  const cunlsdx::FactorItems items{static_cast<int>(num_items),
                                   static_cast<int>(num_factors),
                                   factor_ids,
                                   state_pointers,
                                   residuals,
                                   jacobians};
  THROW_ON_KERNEL_ERROR(cunls::kernels::factor::LinearizeQuadrotor(items, time_steps_,
                                                                   ToCunlsdx(parameters_), stream));
  return true;
}

}  // namespace cunls
