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
 * Each function evaluates the items of `items` (cunls/factor/factor_items.h) on `stream` without
 * host synchronization and returns a Status. No scratch.
 *
 * `time_steps` holds dt per factor (N floats). Each item reads the states its model lists, in
 * order; the outputs are the FactorItems residual and Jacobian rows (residual-only when
 * `items.jacobians` is null).
 */

#pragma once

#include <cuda_runtime.h>

#include "cunls/common/kernel_status.h"
#include "cunls/factor/factor_items.h"
#include "cunlsdx/core/memory.cuh"
#include "cunlsdx/factor/dynamics.cuh"

namespace cunls {
namespace kernels {
namespace dx = ::cunlsdx;
namespace factor {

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
    float *row = out + threadIdx.x * kStride;  // residual, then the Jacobian
    model.Linearize(state_pointers + Model::kStates * t, time_steps[f], row,
                    kJacobian ? row + kRows : nullptr);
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
 * The rows of a rigid-body factor written by a warp: each row goes through the warp's
 * shared-memory stage with coalesced stores (WriteWarpRows); lanes past the end only take part in
 * the stores.
 */
template <int kRows, int kColumns>
struct WarpRows {
  static constexpr int kRowStride = kColumns + 1;  ///< Staging row stride: odd, no bank conflicts.
  float *stage;      ///< 32 kRowStride floats of this warp's shared memory.
  int lane;          ///< threadIdx.x % 32.
  int count;         ///< Items of this warp (<= 32).
  float *residuals;  ///< The warp's first item's residuals.
  float *jacobians;  ///< The warp's first item's Jacobian.
  __device__ __forceinline__ void Residual(const float *values, int rows) const {
    dx::WriteWarpRows<kColumns, kRowStride>(stage, lane, values, rows, count, residuals, kRows);
  }
  __device__ __forceinline__ void JacobianRow(int row, const float *values) const {
    dx::WriteWarpRows<kColumns, kRowStride>(stage, lane, values, kColumns, count,
                                            jacobians + row * kColumns, kRows * kColumns);
  }
};

/** The loaded inputs of one rigid-body factor; identity poses and zeros until loaded. */
template <int kControls>
struct RigidBodyInputs {
  float X[16] = {1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 0.f, 1.f};
  float Y[16] = {1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 0.f, 1.f};
  float v[3] = {}, w[3] = {}, control[kControls] = {}, vn[3] = {}, wn[3] = {};
  float dt = 0.f;
};

/** Control floats of each rigid-body model: the rotor thrusts, or the foot forces. */
__host__ __device__ constexpr int RigidBodyControls(const dx::factor::Quadrotor *) { return 4; }
__host__ __device__ constexpr int RigidBodyControls(const dx::factor::Quadruped *) { return 12; }

/** The quadrotor rows of one factor (cuNLSDx's body of Quadrotor::Linearize). */
template <bool kJacobian, class Sink>
__device__ __forceinline__ void RigidBodyRows(const dx::factor::Quadrotor &model,
                                              const RigidBodyInputs<4> &in, int, const float *,
                                              const float *, const Sink &sink) {
  dx::factor::detail::QuadrotorRows<kJacobian>(model.prm, in.X, in.Y, in.v, in.w, in.control, in.vn,
                                               in.wn, in.dt, sink);
}

/**
 * The quadruped rows of one factor (cuNLSDx's body of Quadruped::Linearize), with the contacts
 * and foot positions of `factor` (4 and 12 floats per factor; zeros for factor < 0).
 */
template <bool kJacobian, class Sink>
__device__ __forceinline__ void RigidBodyRows(const dx::factor::Quadruped &model,
                                              const RigidBodyInputs<12> &in, int factor,
                                              const float *contacts, const float *foot_positions,
                                              const Sink &sink) {
  float contact[4] = {}, feet[12] = {};
  if (factor >= 0) {
#pragma unroll
    for (int i = 0; i < 12; ++i) {
      feet[i] = dx::LoadReadOnly(foot_positions + 12 * static_cast<size_t>(factor) + i);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      contact[i] = dx::LoadReadOnly(contacts + 4 * static_cast<size_t>(factor) + i);
    }
  }
  dx::factor::detail::QuadrupedRows<kJacobian>(model.prm, in.X, in.Y, in.v, in.w, in.control, in.vn,
                                               in.wn, contact, feet, in.dt, sink);
}

/**
 * One thread per item, 32 consecutive items per warp, for the rigid-body models: each warp writes
 * its rows through its own staging buffer. Lanes past the end evaluate identity poses and zeros,
 * whose rows are not stored. `contacts` and `foot_positions`: the quadruped's per-factor inputs
 * (unused for the quadrotor).
 */
template <typename Model, bool kJacobian>
__global__ void __launch_bounds__(kRigidBodyBlock)
    RigidBodyKernel(Model model, const float *__restrict__ time_steps,
                    float const *const *__restrict__ state_pointers, float *__restrict__ residuals,
                    float *__restrict__ jacobians, int num_items,
                    const int *__restrict__ factor_ids, int num_factors,
                    const float *__restrict__ contacts, const float *__restrict__ foot_positions) {
  constexpr int kControls = RigidBodyControls(static_cast<const Model *>(nullptr));
  using Sink = WarpRows<Model::kRows, Model::kColumns>;
  __shared__ float stage_all[kRigidBodyWarps * 32 * Sink::kRowStride];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int warp_first = blockIdx.x * kRigidBodyBlock + warp * 32;
  const int count = min(32, num_items - warp_first);
  if (count <= 0) {
    return;  // whole warp past the end
  }

  // Inputs: lanes past the end keep the identity poses and zeros; their rows are not stored.
  RigidBodyInputs<kControls> in;
  int factor = -1;
  if (lane < count) {
    const int t = warp_first + lane;
    // The factor index through the restrict-qualified factor_ids: read-only loads.
    factor = FactorItems{num_items, num_factors, factor_ids}.Factor(t);
    dx::factor::detail::LoadRigidBodyStates(state_pointers + 7 * static_cast<size_t>(t), kControls,
                                            in.X, in.Y, in.v, in.w, in.control, in.vn, in.wn);
    in.dt = dx::LoadReadOnly(time_steps + factor);
  }

  const Sink sink{stage_all + warp * 32 * Sink::kRowStride, lane, count,
                  residuals + static_cast<size_t>(warp_first) * Model::kRows,
                  kJacobian
                      ? jacobians + static_cast<size_t>(warp_first) * Model::kRows * Model::kColumns
                      : nullptr};
  RigidBodyRows<kJacobian>(model, in, factor, contacts, foot_positions, sink);
}

/**
 * Launches the step kernel of `model`: kBlockSize threads per block, kStrideJ (with Jacobians)
 * or kStrideR (residuals only) staged floats per item.
 */
template <int kBlockSize, int kStrideJ, int kStrideR, typename Model>
Status LaunchStep(const Model &model, const FactorItems &items, const float *time_steps,
                  cudaStream_t stream) {
  if (items.num_items <= 0 || items.num_factors <= 0) {
    return Status::kSuccess;
  }
  if (time_steps == nullptr) {
    return Status::kInvalidValue;
  }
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
                       const float *contacts, const float *foot_positions, cudaStream_t stream) {
  if (items.num_items <= 0 || items.num_factors <= 0) {
    return Status::kSuccess;
  }
  if (time_steps == nullptr) {
    return Status::kInvalidValue;
  }
  const unsigned blocks = cunls::kernels::detail::GridSize(items.num_items, kRigidBodyBlock);
  if (items.jacobians != nullptr) {
    RigidBodyKernel<Model, true><<<blocks, kRigidBodyBlock, 0, stream>>>(
        model, time_steps, items.state_pointers, items.residuals, items.jacobians, items.num_items,
        items.factor_ids, items.num_factors, contacts, foot_positions);
  } else {
    RigidBodyKernel<Model, false><<<blocks, kRigidBodyBlock, 0, stream>>>(
        model, time_steps, items.state_pointers, items.residuals, nullptr, items.num_items,
        items.factor_ids, items.num_factors, contacts, foot_positions);
  }
  CUNLS_KERNELS_CUDA(cudaPeekAtLastError());
  return Status::kSuccess;
}

}  // namespace dynamics
}  // namespace detail

/** @brief SE(2) kinematics (SE2Kinematics): 3 residuals, 3 x 9 Jacobian per item. */
inline Status LinearizeSE2Kinematics(const FactorItems &items, const float *time_steps,
                                     cudaStream_t stream) {
  return detail::dynamics::LaunchStep<128, 31, 3>(dx::factor::SE2Kinematics{}, items, time_steps,
                                                  stream);
}

/**
 * @brief SE(2) differential drive (SE2DifferentialDrive): 3 residuals, 3 x 8 Jacobian per item.
 */
inline Status LinearizeSE2DifferentialDrive(const FactorItems &items, const float *time_steps,
                                            float wheel_radius, float track_width,
                                            cudaStream_t stream) {
  return detail::dynamics::LaunchStep<128, 27, 3>(
      dx::factor::SE2DifferentialDrive{wheel_radius, track_width}, items, time_steps, stream);
}

/** @brief SE(2) kinematic bicycle (SE2KinematicBicycle): 5 residuals, 5 x 12 Jacobian. */
inline Status LinearizeSE2KinematicBicycle(const FactorItems &items, const float *time_steps,
                                           float wheelbase, cudaStream_t stream) {
  return detail::dynamics::LaunchStep<128, 65, 5>(dx::factor::SE2KinematicBicycle{wheelbase}, items,
                                                  time_steps, stream);
}

/** @brief SE(3) kinematics (SE3Kinematics): 6 residuals, 6 x 18 Jacobian per item. */
inline Status LinearizeSE3Kinematics(const FactorItems &items, const float *time_steps,
                                     cudaStream_t stream) {
  // 64 threads per block keep the staging buffer under 48 KB.
  return detail::dynamics::LaunchStep<64, 115, 7>(dx::factor::SE3Kinematics{}, items, time_steps,
                                                  stream);
}

/**
 * @brief SE(3) differential drive (SE3DifferentialDrive): 4 residuals, 4 x 14 Jacobian per item.
 */
inline Status LinearizeSE3DifferentialDrive(const FactorItems &items, const float *time_steps,
                                            float wheel_radius, float track_width,
                                            cudaStream_t stream) {
  return detail::dynamics::LaunchStep<128, 61, 5>(
      dx::factor::SE3DifferentialDrive{wheel_radius, track_width}, items, time_steps, stream);
}

/** @brief SE(3) kinematic bicycle (SE3KinematicBicycle): 6 residuals, 6 x 18 Jacobian. */
inline Status LinearizeSE3KinematicBicycle(const FactorItems &items, const float *time_steps,
                                           float wheelbase, cudaStream_t stream) {
  // 64 threads per block keep the staging buffer under 48 KB.
  return detail::dynamics::LaunchStep<64, 115, 7>(dx::factor::SE3KinematicBicycle{wheelbase}, items,
                                                  time_steps, stream);
}

/** @brief SO(3) kinematics (SO3Kinematics): 3 residuals, 3 x 9 Jacobian per item. */
inline Status LinearizeSO3Kinematics(const FactorItems &items, const float *time_steps,
                                     cudaStream_t stream) {
  return detail::dynamics::LaunchStep<128, 31, 3>(dx::factor::SO3Kinematics{}, items, time_steps,
                                                  stream);
}

/** @brief Quadrotor (Quadrotor): 12 residuals, 12 x 28 Jacobian per item. */
inline Status LinearizeQuadrotor(const FactorItems &items, const float *time_steps,
                                 const dx::factor::QuadrotorParameters &parameters,
                                 cudaStream_t stream) {
  return detail::dynamics::LaunchRigidBody(dx::factor::Quadrotor{parameters}, items, time_steps,
                                           nullptr, nullptr, stream);
}

/**
 * @brief Quadruped (Quadruped): 12 residuals, 12 x 36 Jacobian per item. `contacts`: 4 floats
 * per factor; `foot_positions`: 12 floats per factor.
 */
inline Status LinearizeQuadruped(const FactorItems &items, const float *time_steps,
                                 const float *contacts, const float *foot_positions,
                                 const dx::factor::QuadrupedParameters &parameters,
                                 cudaStream_t stream) {
  if (contacts == nullptr || foot_positions == nullptr) {
    return Status::kInvalidValue;
  }
  return detail::dynamics::LaunchRigidBody(dx::factor::Quadruped{parameters}, items, time_steps,
                                           contacts, foot_positions, stream);
}

}  // namespace factor
}  // namespace kernels
}  // namespace cunls
