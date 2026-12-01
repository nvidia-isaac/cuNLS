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

// The camera projection factors (ReprojectionFactorBatch, PnPFactorBatch): the linearization
// kernels are in cunls/factor/reprojection_kernels.cuh, on cuNLSDx's device functions.

#include "cunls/common/helper.h"
#include "cunls/factor/pnp_factor_batch.h"
#include "cunls/factor/reprojection_factor_batch.h"
#include "cunls/factor/reprojection_kernels.cuh"

namespace cunls {

namespace {

static_assert(sizeof(Vector<2>) == 2 * sizeof(float), "observations are 2 packed floats");
static_assert(sizeof(Vector<3>) == 3 * sizeof(float), "points are 3 packed floats");
static_assert(sizeof(SE3Transform) == 16 * sizeof(float), "poses are 16 packed floats");

const float *Floats(const void *data) { return reinterpret_cast<const float *>(data); }

}  // namespace

ReprojectionFactorBatch::ReprojectionFactorBatch(const Vector<2> *observations, size_t capacity,
                                                 float z_threshold)
    : SizedFactorBatch(capacity), observations_(observations), z_threshold_(z_threshold) {}

ReprojectionFactorBatch::ReprojectionFactorBatch(const Vector<2> *observations,
                                                 const SE3Transform *poses_camera_from_rig,
                                                 size_t capacity, float z_threshold)
    : SizedFactorBatch(capacity),
      observations_(observations),
      poses_camera_from_rig_(poses_camera_from_rig),
      z_threshold_(z_threshold) {}

bool ReprojectionFactorBatch::Evaluate(float *residuals, float *jacobians,
                                       float const *const *state_pointers, cudaStream_t stream,
                                       const int *factor_ids, size_t num_factor_ids) const {
  const size_t num_items = num_factor_ids == 0 ? NumActiveFactors() : num_factor_ids;
  if (num_items == 0 || NumActiveFactors() == 0) {
    return true;
  }
  const cunlsdx::FactorItems items{static_cast<int>(num_items),
                                   static_cast<int>(NumActiveFactors()),
                                   factor_ids,
                                   state_pointers,
                                   residuals,
                                   jacobians};
  THROW_ON_KERNEL_ERROR(cunls::kernels::factor::LinearizeReprojection(
      items, Floats(observations_), Floats(poses_camera_from_rig_), z_threshold_, stream));
  return true;
}

PnPFactorBatch::PnPFactorBatch(const Vector<2> *observations, const Vector<3> *points_world,
                               size_t capacity, float z_threshold)
    : SizedFactorBatch(capacity),
      observations_(observations),
      points_world_(points_world),
      z_threshold_(z_threshold) {}

PnPFactorBatch::PnPFactorBatch(const Vector<2> *observations,
                               const SE3Transform *poses_camera_from_rig,
                               const Vector<3> *points_world, size_t capacity, float z_threshold)
    : SizedFactorBatch(capacity),
      observations_(observations),
      points_world_(points_world),
      poses_camera_from_rig_(poses_camera_from_rig),
      z_threshold_(z_threshold) {}

bool PnPFactorBatch::Evaluate(float *residuals, float *jacobians,
                              float const *const *state_pointers, cudaStream_t stream,
                              const int *factor_ids, size_t num_factor_ids) const {
  const size_t num_items = num_factor_ids == 0 ? NumActiveFactors() : num_factor_ids;
  if (num_items == 0 || NumActiveFactors() == 0) {
    return true;
  }
  const cunlsdx::FactorItems items{static_cast<int>(num_items),
                                   static_cast<int>(NumActiveFactors()),
                                   factor_ids,
                                   state_pointers,
                                   residuals,
                                   jacobians};
  THROW_ON_KERNEL_ERROR(
      cunls::kernels::factor::LinearizePnP(items, Floats(observations_), Floats(points_world_),
                                           Floats(poses_camera_from_rig_), z_threshold_, stream));
  return true;
}

}  // namespace cunls
