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

#include <cuda_runtime.h>

#include <numeric>
#include <stdexcept>
#include <string>

#include "cunls/common/helper.h"
#include "cunls/common/log.h"
#include "cunls/factor/constraint_factor_batch.h"
#include "cunls/factor/wrapper_kernels.cuh"

namespace cunls {

namespace {

size_t JacobianPitch(const FactorBatch &batch) {
  const auto sizes = batch.StateSizes();
  return std::accumulate(sizes.begin(), sizes.end(), size_t{0});
}

}  // namespace

void ApplyAugmentedLagrangian(ConstraintKind kind, float scale, const float *multipliers,
                              const float *penalties, float *values, float *jacobians, size_t rows,
                              size_t jacobian_pitch, size_t num_items, const int *factor_ids,
                              size_t num_factors, cudaStream_t stream) {
  const cunls::FactorItems items{static_cast<int>(num_items),
                                 static_cast<int>(num_factors),
                                 factor_ids,
                                 nullptr,
                                 values,
                                 jacobians};
  THROW_ON_KERNEL_ERROR(cunls::kernels::factor::ApplyAugmentedLagrangian(
      items, rows, jacobian_pitch, kind == ConstraintKind::kInequality, scale, multipliers,
      penalties, stream));
}

void ScaleConstraintRows(float scale, float *values, size_t num_values, float *jacobians,
                         size_t num_jacobian_values, cudaStream_t stream) {
  THROW_ON_KERNEL_ERROR(cunls::kernels::factor::ScaleConstraintRows(
      scale, values, num_values, jacobians, num_jacobian_values, stream));
}

ConstraintFactorBatchBase::ConstraintFactorBatchBase(ConstraintKind kind, float scale)
    : kind_(kind), scale_(scale) {
  if (!(scale > 0.f)) {
    throw std::invalid_argument("Constraint factor batch: scale must be positive, got " +
                                std::to_string(scale));
  }
}

ConstraintFactorBatchBase::ConstraintFactorBatchBase(ConstraintKind kind, float scale,
                                                     size_t capacity)
    : FactorBatch(capacity), kind_(kind), scale_(scale) {
  if (!(scale > 0.f)) {
    throw std::invalid_argument("Constraint factor batch: scale must be positive, got " +
                                std::to_string(scale));
  }
}

void ConstraintFactorBatchBase::AllocateMultipliers() {
  const size_t capacity = Capacity();
  multipliers_ = dvector<float>(0.f, capacity * ResidualsSize());
  penalties_ = dvector<float>(kDefaultPenalty, capacity);
}

void ConstraintFactorBatchBase::ResetMultipliers(cudaStream_t stream) {
  if (multipliers_.size() == 0) {
    return;
  }
  THROW_ON_CUDA_ERROR(
      cudaMemsetAsync(multipliers_.data(), 0, multipliers_.size() * sizeof(float), stream));
}

void ConstraintFactorBatchBase::SetPenalty(float penalty, cudaStream_t stream) {
  if (!(penalty > 0.f)) {
    throw std::invalid_argument("SetPenalty: the penalty must be positive, got " +
                                std::to_string(penalty));
  }
  if (penalties_.size() == 0) {
    return;
  }
  THROW_ON_KERNEL_ERROR(
      cunls::kernels::factor::FillFloats(penalty, penalties_.data(), penalties_.size(), stream));
}

bool ConstraintFactorBatchBase::Evaluate(float *residuals, float *jacobians,
                                         float const *const *state_pointers, cudaStream_t stream,
                                         const int *factor_ids, size_t num_factor_ids) const {
  const size_t num_factors = NumActiveFactors();
  const size_t num_items = num_factor_ids == 0 ? num_factors : num_factor_ids;
  if (num_items == 0 || num_factors == 0) {
    return true;
  }
  if (!EvaluateConstraintRows(residuals, jacobians, state_pointers, stream, factor_ids,
                              num_items)) {
    return false;
  }
  ApplyAugmentedLagrangian(kind_, scale_, multipliers_.data(), penalties_.data(), residuals,
                           jacobians, ResidualsSize(), JacobianPitch(*this), num_items, factor_ids,
                           num_factors, stream);
  return true;
}

bool ConstraintFactorBatchBase::EvaluateConstraint(float *values, float *jacobians,
                                                   float const *const *state_pointers,
                                                   cudaStream_t stream, const int *factor_ids,
                                                   size_t num_factor_ids) const {
  const size_t num_factors = NumActiveFactors();
  const size_t num_items = num_factor_ids == 0 ? num_factors : num_factor_ids;
  if (num_items == 0 || num_factors == 0) {
    return true;
  }
  if (!EvaluateConstraintRows(values, jacobians, state_pointers, stream, factor_ids, num_items)) {
    return false;
  }
  const size_t num_values = num_items * ResidualsSize();
  ScaleConstraintRows(scale_, values, num_values, jacobians, num_values * JacobianPitch(*this),
                      stream);
  return true;
}

ConstraintFactorBatch::ConstraintFactorBatch(FactorBatch *inner, ConstraintKind kind, float scale)
    : ConstraintFactorBatchBase(kind, scale), inner_(inner) {
  if (inner_ == nullptr) {
    const std::string msg = "ConstraintFactorBatch: the wrapped factor batch must not be null";
    LogError(msg);
    throw std::invalid_argument(msg);
  }
  AllocateMultipliers();
}

}  // namespace cunls
