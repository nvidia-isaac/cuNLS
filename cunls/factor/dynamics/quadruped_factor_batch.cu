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
#include "cunls/factor/dynamics/quadruped_factor_batch.h"

namespace cunls {

namespace {

// QuadrupedParameters and cuNLSDx's are the same plain struct of floats.
using DxQuadrupedParameters = cunlsdx::factor::QuadrupedParameters;
static_assert(sizeof(QuadrupedParameters) == sizeof(DxQuadrupedParameters));
static_assert(offsetof(QuadrupedParameters, mass) == offsetof(DxQuadrupedParameters, mass));
static_assert(offsetof(QuadrupedParameters, inertia) == offsetof(DxQuadrupedParameters, inertia));
static_assert(offsetof(QuadrupedParameters, gravity) == offsetof(DxQuadrupedParameters, gravity));

const DxQuadrupedParameters &ToCunlsdx(const QuadrupedParameters &parameters) {
  return *reinterpret_cast<const DxQuadrupedParameters *>(&parameters);
}

}  // namespace

QuadrupedFactorBatch::QuadrupedFactorBatch(const float *time_steps, const float *contacts,
                                           const float *foot_positions,
                                           const QuadrupedParameters &parameters, size_t capacity)
    : SizedFactorBatch(capacity),
      time_steps_(time_steps),
      contacts_(contacts),
      foot_positions_(foot_positions),
      parameters_(parameters) {
  if (time_steps_ == nullptr || contacts_ == nullptr || foot_positions_ == nullptr) {
    throw std::invalid_argument(
        "QuadrupedFactorBatch: time_steps, contacts and foot_positions must not be null");
  }
  if (!(parameters_.mass > 0.f) || !(parameters_.inertia[0] > 0.f) ||
      !(parameters_.inertia[1] > 0.f) || !(parameters_.inertia[2] > 0.f)) {
    throw std::invalid_argument("QuadrupedFactorBatch: mass and inertia must be positive");
  }
}

bool QuadrupedFactorBatch::Evaluate(float *residuals, float *jacobians,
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
  THROW_ON_KERNEL_ERROR(cunls::kernels::factor::LinearizeQuadruped(
      items, time_steps_, contacts_, foot_positions_, ToCunlsdx(parameters_), stream));
  return true;
}

}  // namespace cunls
