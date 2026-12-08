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
 * @file reprojection_kernels.cuh
 * @brief Linearize the projection factors of
 * cunlsdx/factor/reprojection.cuh. Each function evaluates the items of `items`
 * (cunls/factor/factor_items.h) on `stream` without host synchronization and returns a Status.
 * Per factor: `observations` 2 floats, `points_world` 3 floats, `camera_from_rig` 16 floats
 * (row-major 4 x 4; null: the camera is the rig). No scratch.
 */

#pragma once

#include <cuda_runtime.h>

#include "cunls/common/kernel_status.h"
#include "cunls/factor/factor_items.h"
#include "cunlsdx/factor/reprojection.cuh"

namespace cunls {
namespace kernels {
namespace dx = ::cunlsdx;
namespace factor {

namespace detail {
namespace projection {

constexpr int kBlock = 256;  ///< threads per block

/**
 * One thread per item (ProjectionLinearize). States: the pose and, with kPointState, the point.
 * Nothing is written without residuals (the Jacobian needs the residual pass).
 */
template <bool kPointState>
__global__ void ProjectionKernel(FactorItems items, const float *observations,
                                 const float *points_world, const float *camera_from_rig,
                                 float z_threshold) {
  const int tid = threadIdx.x + blockIdx.x * blockDim.x;
  if (tid >= items.num_items || items.residuals == nullptr) {
    return;
  }

  // Offsets in size_t: 16 * factor overflows int from 2^27 factors.
  const size_t factor = static_cast<size_t>(items.Factor(tid));
  constexpr int kStates = kPointState ? 2 : 1;
  const float *pose = items.state_pointers[static_cast<size_t>(tid) * kStates];
  const float *point = kPointState ? items.state_pointers[static_cast<size_t>(tid) * kStates + 1]
                                   : points_world + 3 * factor;
  const float *E = camera_from_rig != nullptr ? camera_from_rig + 16 * factor : nullptr;
  dx::factor::ProjectionLinearize<kPointState>(pose, point, E, observations + 2 * factor,
                                               z_threshold, items.ItemResiduals(tid, 2),
                                               items.ItemJacobian(tid, kPointState ? 18 : 12));
}

}  // namespace projection
}  // namespace detail

/**
 * @brief Reprojection: states [world_from_rig pose, 3D point] per item; 2 residuals, 2 x 9
 * Jacobian.
 */
inline Status LinearizeReprojection(const FactorItems &items, const float *observations,
                                    const float *camera_from_rig, float z_threshold,
                                    cudaStream_t stream) {
  if (items.num_items <= 0 || items.num_factors <= 0) {
    return Status::kSuccess;
  }
  if (observations == nullptr) {
    return Status::kInvalidValue;
  }
  detail::projection::ProjectionKernel<true>
      <<<cunls::kernels::detail::GridSize(items.num_items, detail::projection::kBlock),
         detail::projection::kBlock, 0, stream>>>(items, observations, nullptr, camera_from_rig,
                                                  z_threshold);
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

/**
 * @brief PnP: state [world_from_rig pose] per item, fixed points `points_world`; 2 residuals,
 * 2 x 6 Jacobian.
 */
inline Status LinearizePnP(const FactorItems &items, const float *observations,
                           const float *points_world, const float *camera_from_rig,
                           float z_threshold, cudaStream_t stream) {
  if (items.num_items <= 0 || items.num_factors <= 0) {
    return Status::kSuccess;
  }
  if (observations == nullptr || points_world == nullptr) {
    return Status::kInvalidValue;
  }
  detail::projection::ProjectionKernel<false>
      <<<cunls::kernels::detail::GridSize(items.num_items, detail::projection::kBlock),
         detail::projection::kBlock, 0, stream>>>(items, observations, points_world,
                                                  camera_from_rig, z_threshold);
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

}  // namespace factor
}  // namespace kernels
}  // namespace cunls
