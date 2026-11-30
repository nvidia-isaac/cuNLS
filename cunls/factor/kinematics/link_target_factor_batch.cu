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

// The link-target factors: the linearization kernels are in
// cunls/factor/kinematics/kinematics_kernels.cuh, on cuNLSDx's device functions.

#include <stdexcept>
#include <string>

#include "cunls/common/helper.h"
#include "cunls/factor/kinematics/kinematics_kernels.cuh"
#include "cunls/factor/kinematics/link_target_factor_batch.h"

namespace cunls {

namespace {

void RequireNonNull(const void *p, const char *cls, const char *name) {
  if (p == nullptr) {
    throw std::invalid_argument(std::string(cls) + ": " + name +
                                " is null (expected a device array). Fix: pass the " + name +
                                " array.");
  }
}

size_t NumItems(size_t num_factors, size_t num_factor_ids) {
  return num_factor_ids == 0 ? num_factors : num_factor_ids;
}

cunlsdx::FactorItems Items(size_t num_items, size_t num_factors, const int *factor_ids,
                           float const *const *state_pointers, float *residuals, float *jacobians) {
  return {static_cast<int>(num_items),
          static_cast<int>(num_factors),
          factor_ids,
          state_pointers,
          residuals,
          jacobians};
}

}  // namespace

LinkPositionFactorBatch::LinkPositionFactorBatch(const ArticulationTopology &topology,
                                                 const int *links, const float *points,
                                                 const float *targets, const float *weights,
                                                 size_t capacity)
    : ArticulationFactorBatch(topology, 3, capacity),
      links_(links),
      points_(points),
      targets_(targets),
      weights_(weights) {
  RequireNonNull(links, "LinkPositionFactorBatch", "links");
  RequireNonNull(points, "LinkPositionFactorBatch", "points");
  RequireNonNull(targets, "LinkPositionFactorBatch", "targets");
}

bool LinkPositionFactorBatch::Evaluate(float *residuals, float *jacobians,
                                       float const *const *state_pointers, cudaStream_t stream,
                                       const int *factor_ids, size_t num_factor_ids) const {
  const size_t n = NumItems(NumActiveFactors(), num_factor_ids);
  if (n == 0 || NumActiveFactors() == 0) return true;
  THROW_ON_KERNEL_ERROR(cunls::kernels::factor::LinearizeLinkPosition(
      DxView(), Items(n, NumActiveFactors(), factor_ids, state_pointers, residuals, jacobians),
      links_, points_, targets_, weights_, stream));
  return true;
}

LinkOrientationFactorBatch::LinkOrientationFactorBatch(const ArticulationTopology &topology,
                                                       const int *links, const float *offsets,
                                                       const float *targets, const float *weights,
                                                       size_t capacity)
    : ArticulationFactorBatch(topology, 3, capacity),
      links_(links),
      offsets_(offsets),
      targets_(targets),
      weights_(weights) {
  RequireNonNull(links, "LinkOrientationFactorBatch", "links");
  RequireNonNull(targets, "LinkOrientationFactorBatch", "targets");
}

bool LinkOrientationFactorBatch::Evaluate(float *residuals, float *jacobians,
                                          float const *const *state_pointers, cudaStream_t stream,
                                          const int *factor_ids, size_t num_factor_ids) const {
  const size_t n = NumItems(NumActiveFactors(), num_factor_ids);
  if (n == 0 || NumActiveFactors() == 0) return true;
  THROW_ON_KERNEL_ERROR(cunls::kernels::factor::LinearizeLinkOrientation(
      DxView(), Items(n, NumActiveFactors(), factor_ids, state_pointers, residuals, jacobians),
      links_, offsets_, targets_, weights_, stream));
  return true;
}

LinkPoseFactorBatch::LinkPoseFactorBatch(const ArticulationTopology &topology, const int *links,
                                         const float *offsets, const float *targets,
                                         const float *weights, size_t capacity)
    : ArticulationFactorBatch(topology, 6, capacity),
      links_(links),
      offsets_(offsets),
      targets_(targets),
      weights_(weights) {
  RequireNonNull(links, "LinkPoseFactorBatch", "links");
  RequireNonNull(targets, "LinkPoseFactorBatch", "targets");
}

bool LinkPoseFactorBatch::Evaluate(float *residuals, float *jacobians,
                                   float const *const *state_pointers, cudaStream_t stream,
                                   const int *factor_ids, size_t num_factor_ids) const {
  const size_t n = NumItems(NumActiveFactors(), num_factor_ids);
  if (n == 0 || NumActiveFactors() == 0) return true;
  THROW_ON_KERNEL_ERROR(cunls::kernels::factor::LinearizeLinkPose(
      DxView(), Items(n, NumActiveFactors(), factor_ids, state_pointers, residuals, jacobians),
      links_, offsets_, targets_, weights_, stream));
  return true;
}

}  // namespace cunls
