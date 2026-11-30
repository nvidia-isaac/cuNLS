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
 * @file motion_prior_factor_batches.cu
 * @brief The constant-velocity and constant-acceleration motion priors of SO(2), SO(3), SE(2)
 * and SE(3): the linearization kernels are in cunls/factor/motion/motion_kernels.cuh, one fused
 * kernel templated on the group and the order, on cuNLSDx's device functions.
 */

#include "cunls/common/helper.h"
#include "cunls/factor/motion/constant_acceleration_se2_factor_batch.h"
#include "cunls/factor/motion/constant_acceleration_se3_factor_batch.h"
#include "cunls/factor/motion/constant_acceleration_so2_factor_batch.h"
#include "cunls/factor/motion/constant_acceleration_so3_factor_batch.h"
#include "cunls/factor/motion/constant_velocity_se2_factor_batch.h"
#include "cunls/factor/motion/constant_velocity_se3_factor_batch.h"
#include "cunls/factor/motion/constant_velocity_so2_factor_batch.h"
#include "cunls/factor/motion/constant_velocity_so3_factor_batch.h"
#include "cunls/factor/motion/motion_kernels.cuh"

namespace cunls {

namespace {

using SO2Group = cunlsdx::factor::MotionSO2;
using SO3Group = cunlsdx::factor::MotionSO3;
using SE2Group = cunlsdx::factor::MotionSE2;
using SE3Group = cunlsdx::factor::MotionSE3;

/** Evaluates the motion prior of group G and order kOrder (FactorBatch item contract). */
template <class G, int kOrder>
bool EvaluateMotionPrior(const float *dt_ptr, size_t num_active_factors, float *residuals,
                         float *jacobians, float const *const *state_pointers, cudaStream_t stream,
                         const int *factor_ids, size_t num_factor_ids) {
  const size_t num_items = num_factor_ids == 0 ? num_active_factors : num_factor_ids;
  if (num_items == 0 || num_active_factors == 0) return true;
  const cunlsdx::FactorItems items{static_cast<int>(num_items),
                                   static_cast<int>(num_active_factors),
                                   factor_ids,
                                   state_pointers,
                                   residuals,
                                   jacobians};
  const cunls::kernels::Status status =
      cunls::kernels::factor::LinearizeMotionPrior<G, kOrder>(items, dt_ptr, stream);
  THROW_ON_KERNEL_ERROR(status);
  return true;
}

}  // namespace

// ---------------------------------------------------------------------------
// Constant velocity
// ---------------------------------------------------------------------------

ConstantVelocitySO2FactorBatch::ConstantVelocitySO2FactorBatch(const float *dt_ptr, size_t capacity)
    : SizedFactorBatch(capacity), dt_ptr_(dt_ptr) {}

bool ConstantVelocitySO2FactorBatch::Evaluate(float *residuals, float *jacobians,
                                              float const *const *state_pointers,
                                              cudaStream_t stream, const int *factor_ids,
                                              size_t num_factor_ids) const {
  return EvaluateMotionPrior<SO2Group, 2>(dt_ptr_, NumActiveFactors(), residuals, jacobians,
                                          state_pointers, stream, factor_ids, num_factor_ids);
}

ConstantVelocitySO3FactorBatch::ConstantVelocitySO3FactorBatch(const float *dt_ptr, size_t capacity)
    : SizedFactorBatch(capacity), dt_ptr_(dt_ptr) {}

bool ConstantVelocitySO3FactorBatch::Evaluate(float *residuals, float *jacobians,
                                              float const *const *state_pointers,
                                              cudaStream_t stream, const int *factor_ids,
                                              size_t num_factor_ids) const {
  return EvaluateMotionPrior<SO3Group, 2>(dt_ptr_, NumActiveFactors(), residuals, jacobians,
                                          state_pointers, stream, factor_ids, num_factor_ids);
}

ConstantVelocitySE2FactorBatch::ConstantVelocitySE2FactorBatch(const float *dt_ptr, size_t capacity)
    : SizedFactorBatch(capacity), dt_ptr_(dt_ptr) {}

bool ConstantVelocitySE2FactorBatch::Evaluate(float *residuals, float *jacobians,
                                              float const *const *state_pointers,
                                              cudaStream_t stream, const int *factor_ids,
                                              size_t num_factor_ids) const {
  return EvaluateMotionPrior<SE2Group, 2>(dt_ptr_, NumActiveFactors(), residuals, jacobians,
                                          state_pointers, stream, factor_ids, num_factor_ids);
}

ConstantVelocitySE3FactorBatch::ConstantVelocitySE3FactorBatch(const float *dt_ptr, size_t capacity)
    : SizedFactorBatch(capacity), dt_ptr_(dt_ptr) {}

bool ConstantVelocitySE3FactorBatch::Evaluate(float *residuals, float *jacobians,
                                              float const *const *state_pointers,
                                              cudaStream_t stream, const int *factor_ids,
                                              size_t num_factor_ids) const {
  return EvaluateMotionPrior<SE3Group, 2>(dt_ptr_, NumActiveFactors(), residuals, jacobians,
                                          state_pointers, stream, factor_ids, num_factor_ids);
}

// ---------------------------------------------------------------------------
// Constant acceleration
// ---------------------------------------------------------------------------

ConstantAccelerationSO2FactorBatch::ConstantAccelerationSO2FactorBatch(const float *dt_ptr,
                                                                       size_t capacity)
    : SizedFactorBatch(capacity), dt_ptr_(dt_ptr) {}

bool ConstantAccelerationSO2FactorBatch::Evaluate(float *residuals, float *jacobians,
                                                  float const *const *state_pointers,
                                                  cudaStream_t stream, const int *factor_ids,
                                                  size_t num_factor_ids) const {
  return EvaluateMotionPrior<SO2Group, 3>(dt_ptr_, NumActiveFactors(), residuals, jacobians,
                                          state_pointers, stream, factor_ids, num_factor_ids);
}

ConstantAccelerationSO3FactorBatch::ConstantAccelerationSO3FactorBatch(const float *dt_ptr,
                                                                       size_t capacity)
    : SizedFactorBatch(capacity), dt_ptr_(dt_ptr) {}

bool ConstantAccelerationSO3FactorBatch::Evaluate(float *residuals, float *jacobians,
                                                  float const *const *state_pointers,
                                                  cudaStream_t stream, const int *factor_ids,
                                                  size_t num_factor_ids) const {
  return EvaluateMotionPrior<SO3Group, 3>(dt_ptr_, NumActiveFactors(), residuals, jacobians,
                                          state_pointers, stream, factor_ids, num_factor_ids);
}

ConstantAccelerationSE2FactorBatch::ConstantAccelerationSE2FactorBatch(const float *dt_ptr,
                                                                       size_t capacity)
    : SizedFactorBatch(capacity), dt_ptr_(dt_ptr) {}

bool ConstantAccelerationSE2FactorBatch::Evaluate(float *residuals, float *jacobians,
                                                  float const *const *state_pointers,
                                                  cudaStream_t stream, const int *factor_ids,
                                                  size_t num_factor_ids) const {
  return EvaluateMotionPrior<SE2Group, 3>(dt_ptr_, NumActiveFactors(), residuals, jacobians,
                                          state_pointers, stream, factor_ids, num_factor_ids);
}

ConstantAccelerationSE3FactorBatch::ConstantAccelerationSE3FactorBatch(const float *dt_ptr,
                                                                       size_t capacity)
    : SizedFactorBatch(capacity), dt_ptr_(dt_ptr) {}

bool ConstantAccelerationSE3FactorBatch::Evaluate(float *residuals, float *jacobians,
                                                  float const *const *state_pointers,
                                                  cudaStream_t stream, const int *factor_ids,
                                                  size_t num_factor_ids) const {
  return EvaluateMotionPrior<SE3Group, 3>(dt_ptr_, NumActiveFactors(), residuals, jacobians,
                                          state_pointers, stream, factor_ids, num_factor_ids);
}

}  // namespace cunls
