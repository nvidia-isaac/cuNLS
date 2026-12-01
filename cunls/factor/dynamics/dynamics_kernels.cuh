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
 * @file dynamics_kernels.cuh
 * @brief Linearize the dynamics factors of cunlsdx/factor/dynamics.cuh.
 * Each function evaluates the items of `items` (cunlsdx/core/items.h) on `stream` without
 * host synchronization and returns a Status. No scratch.
 *
 * `time_steps` holds dt per factor (N floats). Each item reads the states its model lists, in
 * order; the outputs are the FactorItems residual and Jacobian rows (residual-only when
 * `items.jacobians` is null).
 */

#pragma once

#include <cuda_runtime.h>

#include "cunls/common/kernel_status.h"
#include "cunlsdx/core/items.h"
#include "cunlsdx/factor/dynamics.cuh"

namespace cunls {
namespace kernels {
using namespace ::cunlsdx;
namespace factor {
using namespace ::cunlsdx::factor;

namespace detail {
namespace dynamics {

constexpr int kRigidBodyWarps = 4;                     ///< warps per block of the rigid-body kernel
constexpr int kRigidBodyBlock = 32 * kRigidBodyWarps;  ///< threads per block

/**
 * One thread per item of a step model. The per-item outputs are staged in shared memory
 * (kStride floats per item: odd, no bank conflicts) and the block then writes its contiguous
 * ranges of residuals and Jacobians with coalesced stores. kJacobian selects the residual-only
 * variant at compile time.
 */
template <typename Model, int kBlockSize, int kStride, bool kJacobian>
__global__ void __launch_bounds__(kBlockSize)
    StepKernel(Model model, const float *__restrict__ time_steps,
               float const *const *__restrict__ state_pointers, float *__restrict__ residuals,
               float *__restrict__ jacobians, int num_items, const int *__restrict__ factor_ids,
               int num_factors) {
  constexpr int kRows = Model::kRows;
  constexpr int kJacobianSize = Model::kRows * Model::kColumns;
  __shared__ float out[kBlockSize * kStride];
  const int first = blockIdx.x * kBlockSize;
  const int t = first + threadIdx.x;

  if (t < num_items) {
    // Through the restrict-qualified factor_ids: read-only loads.
    const int f = FactorItems{num_items, num_factors, factor_ids}.Factor(t);
    model.template Item<kJacobian>(state_pointers + Model::kStates * t, time_steps + f,
                                   out + threadIdx.x * kStride);
  }
  __syncthreads();

  // Coalesced block writes: items [first, first + count) are contiguous in the outputs.
  const int count = min(kBlockSize, num_items - first);
  for (int i = threadIdx.x; i < count * kRows; i += kBlockSize) {
    residuals[static_cast<size_t>(first) * kRows + i] = out[(i / kRows) * kStride + i % kRows];
  }
  if constexpr (kJacobian) {
    for (int i = threadIdx.x; i < count * kJacobianSize; i += kBlockSize) {
      jacobians[static_cast<size_t>(first) * kJacobianSize + i] =
          out[(i / kJacobianSize) * kStride + kRows + i % kJacobianSize];
    }
  }
}

/**
 * One thread per item, 32 consecutive items per warp, for the rigid-body models: each warp
 * writes its rows through its own staging buffer (Model::Warp).
 */
template <typename Model, bool kJacobian>
__global__ void __launch_bounds__(kRigidBodyBlock)
    RigidBodyKernel(Model model, const float *__restrict__ time_steps,
                    float const *const *__restrict__ state_pointers, float *__restrict__ residuals,
                    float *__restrict__ jacobians, int num_items,
                    const int *__restrict__ factor_ids, int num_factors) {
  __shared__ float stage_all[kRigidBodyWarps * 32 * Model::kRowStride];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  float *stage = stage_all + warp * 32 * Model::kRowStride;
  const int warp_first = blockIdx.x * kRigidBodyBlock + warp * 32;
  // The factor index through the restrict-qualified factor_ids: read-only loads.
  const FactorItems items{num_items, num_factors, factor_ids};
  model.template Warp<kJacobian>(items, time_steps, state_pointers, residuals, jacobians,
                                 warp_first, lane, stage);
}

/**
 * Launches the step kernel of `model`: kBlockSize threads per block, kStrideJ (with Jacobians)
 * or kStrideR (residuals only) staged floats per item.
 */
template <int kBlockSize, int kStrideJ, int kStrideR, typename Model>
Status LaunchStep(const Model &model, const FactorItems &items, const float *time_steps,
                  cudaStream_t stream) {
  if (items.num_items <= 0 || items.num_factors <= 0) return Status::kSuccess;
  if (time_steps == nullptr) return Status::kInvalidValue;
  const unsigned blocks = cunls::kernels::detail::GridSize(items.num_items, kBlockSize);
  if (items.jacobians != nullptr) {
    StepKernel<Model, kBlockSize, kStrideJ, true><<<blocks, kBlockSize, 0, stream>>>(
        model, time_steps, items.state_pointers, items.residuals, items.jacobians, items.num_items,
        items.factor_ids, items.num_factors);
  } else {
    StepKernel<Model, kBlockSize, kStrideR, false><<<blocks, kBlockSize, 0, stream>>>(
        model, time_steps, items.state_pointers, items.residuals, nullptr, items.num_items,
        items.factor_ids, items.num_factors);
  }
  CUNLS_KERNELS_CUDA(cudaPeekAtLastError());
  return Status::kSuccess;
}

/** Launches the rigid-body kernel of `model`. */
template <typename Model>
Status LaunchRigidBody(const Model &model, const FactorItems &items, const float *time_steps,
                       cudaStream_t stream) {
  if (items.num_items <= 0 || items.num_factors <= 0) return Status::kSuccess;
  if (time_steps == nullptr) return Status::kInvalidValue;
  const unsigned blocks = cunls::kernels::detail::GridSize(items.num_items, kRigidBodyBlock);
  if (items.jacobians != nullptr) {
    RigidBodyKernel<Model, true><<<blocks, kRigidBodyBlock, 0, stream>>>(
        model, time_steps, items.state_pointers, items.residuals, items.jacobians, items.num_items,
        items.factor_ids, items.num_factors);
  } else {
    RigidBodyKernel<Model, false><<<blocks, kRigidBodyBlock, 0, stream>>>(
        model, time_steps, items.state_pointers, items.residuals, nullptr, items.num_items,
        items.factor_ids, items.num_factors);
  }
  CUNLS_KERNELS_CUDA(cudaPeekAtLastError());
  return Status::kSuccess;
}

}  // namespace dynamics
}  // namespace detail

/** @brief SE(2) kinematics (SE2Kinematics): 3 residuals, 3 x 9 Jacobian per item. */
inline Status LinearizeSE2Kinematics(const FactorItems &items, const float *time_steps,
                                     cudaStream_t stream) {
  return detail::dynamics::LaunchStep<128, 31, 3>(SE2Kinematics{}, items, time_steps, stream);
}

/**
 * @brief SE(2) differential drive (SE2DifferentialDrive): 3 residuals, 3 x 8 Jacobian per item.
 */
inline Status LinearizeSE2DifferentialDrive(const FactorItems &items, const float *time_steps,
                                            float wheel_radius, float track_width,
                                            cudaStream_t stream) {
  return detail::dynamics::LaunchStep<128, 27, 3>(SE2DifferentialDrive{wheel_radius, track_width},
                                                  items, time_steps, stream);
}

/** @brief SE(2) kinematic bicycle (SE2KinematicBicycle): 5 residuals, 5 x 12 Jacobian. */
inline Status LinearizeSE2KinematicBicycle(const FactorItems &items, const float *time_steps,
                                           float wheelbase, cudaStream_t stream) {
  return detail::dynamics::LaunchStep<128, 65, 5>(SE2KinematicBicycle{wheelbase}, items, time_steps,
                                                  stream);
}

/** @brief SE(3) kinematics (SE3Kinematics): 6 residuals, 6 x 18 Jacobian per item. */
inline Status LinearizeSE3Kinematics(const FactorItems &items, const float *time_steps,
                                     cudaStream_t stream) {
  // 64 threads per block keep the staging buffer under 48 KB.
  return detail::dynamics::LaunchStep<64, 115, 7>(SE3Kinematics{}, items, time_steps, stream);
}

/**
 * @brief SE(3) differential drive (SE3DifferentialDrive): 4 residuals, 4 x 14 Jacobian per item.
 */
inline Status LinearizeSE3DifferentialDrive(const FactorItems &items, const float *time_steps,
                                            float wheel_radius, float track_width,
                                            cudaStream_t stream) {
  return detail::dynamics::LaunchStep<128, 61, 5>(SE3DifferentialDrive{wheel_radius, track_width},
                                                  items, time_steps, stream);
}

/** @brief SE(3) kinematic bicycle (SE3KinematicBicycle): 6 residuals, 6 x 18 Jacobian. */
inline Status LinearizeSE3KinematicBicycle(const FactorItems &items, const float *time_steps,
                                           float wheelbase, cudaStream_t stream) {
  // 64 threads per block keep the staging buffer under 48 KB.
  return detail::dynamics::LaunchStep<64, 115, 7>(SE3KinematicBicycle{wheelbase}, items, time_steps,
                                                  stream);
}

/** @brief SO(3) kinematics (SO3Kinematics): 3 residuals, 3 x 9 Jacobian per item. */
inline Status LinearizeSO3Kinematics(const FactorItems &items, const float *time_steps,
                                     cudaStream_t stream) {
  return detail::dynamics::LaunchStep<128, 31, 3>(SO3Kinematics{}, items, time_steps, stream);
}

/** @brief Quadrotor (Quadrotor): 12 residuals, 12 x 28 Jacobian per item. */
inline Status LinearizeQuadrotor(const FactorItems &items, const float *time_steps,
                                 const ::cunlsdx::factor::QuadrotorParameters &parameters,
                                 cudaStream_t stream) {
  return detail::dynamics::LaunchRigidBody(Quadrotor{parameters}, items, time_steps, stream);
}

/**
 * @brief Quadruped (Quadruped): 12 residuals, 12 x 36 Jacobian per item. `contacts`: 4 floats
 * per factor; `foot_positions`: 12 floats per factor.
 */
inline Status LinearizeQuadruped(const FactorItems &items, const float *time_steps,
                                 const float *contacts, const float *foot_positions,
                                 const ::cunlsdx::factor::QuadrupedParameters &parameters,
                                 cudaStream_t stream) {
  if (contacts == nullptr || foot_positions == nullptr) return Status::kInvalidValue;
  return detail::dynamics::LaunchRigidBody(Quadruped{contacts, foot_positions, parameters}, items,
                                           time_steps, stream);
}

}  // namespace factor
}  // namespace kernels
}  // namespace cunls
