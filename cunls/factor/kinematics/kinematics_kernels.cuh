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
 * @file kinematics_kernels.cuh
 * @brief Linearize kinematic factors on articulated robots, and the two steps of
 * the link-frame wrapper (device part: cunls/factor/kinematics/kinematics_device.cuh). Each
 * function evaluates the items of `items` (cunls/factor/factor_items.h) on `stream` without host
 * synchronization and returns a Status.
 *
 * `v` is the kinematic tree (host copy of the struct, device arrays); each item's state 0 is an
 * articulation instance (cunls/state/articulation_view.h) whose cache of link poses and motion
 * columns is current. Jacobians have v.num_dofs columns for it.
 */

#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <type_traits>

#include "cunls/common/kernel_status.h"
#include "cunls/factor/factor_items.h"
#include "cunls/factor/kinematics/kinematics_device.cuh"
#include "cunls/state/articulation_view.h"

namespace cunls {
namespace kernels {
namespace factor {

namespace detail {

/** Launches the link-target kernel with a lane group sized to the DOF count. */
template <LinkTargetRows kRows>
Status LinkTarget(const ArticulationView &v, const FactorItems &items, const int *links,
                  const float *frames, const float *targets, const float *weights,
                  cudaStream_t stream) {
  if (items.num_items <= 0 || items.num_factors <= 0) {
    return Status::kSuccess;
  }
  if (links == nullptr || targets == nullptr) {
    return Status::kInvalidValue;
  }
  const size_t num_items = static_cast<size_t>(items.num_items);
  float *jacobians = items.jacobians;
  auto launch = [&](auto group) {
    constexpr int G = decltype(group)::value;
    const size_t threads = num_items * G;
    const unsigned blocks = cunls::kernels::detail::GridSize(threads, kKinematicsBlock);
    if (jacobians != nullptr) {
      LinkTargetKernel<kRows, G, true><<<blocks, kKinematicsBlock, 0, stream>>>(
          v, links, frames, targets, weights, items.state_pointers, items.residuals, jacobians,
          items.num_items, items.factor_ids, items.num_factors);
    } else {
      LinkTargetKernel<kRows, G, false><<<blocks, kKinematicsBlock, 0, stream>>>(
          v, links, frames, targets, weights, items.state_pointers, items.residuals, nullptr,
          items.num_items, items.factor_ids, items.num_factors);
    }
  };
  if (jacobians == nullptr) {
    launch(std::integral_constant<int, 1>());  // residuals only: one thread per item
  } else if (v.num_dofs <= 8) {
    launch(std::integral_constant<int, 8>());
  } else if (v.num_dofs <= 16) {
    launch(std::integral_constant<int, 16>());
  } else {
    launch(std::integral_constant<int, 32>());
  }
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

}  // namespace detail

/**
 * @brief Link position targets: r = w ⊙ (R_L c + p_L - target), 3 rows, J 3 x T.
 * @param links One link per factor.
 * @param points The point c on the link, 3 floats per factor.
 * @param targets World positions, 3 floats per factor.
 * @param weights 3 per factor, or null for 1.
 */
inline Status LinearizeLinkPosition(const ArticulationView &v, const FactorItems &items,
                                    const int *links, const float *points, const float *targets,
                                    const float *weights, cudaStream_t stream) {
  return detail::LinkTarget<LinkTargetRows::kPosition>(v, items, links, points, targets, weights,
                                                       stream);
}

/**
 * @brief Link orientation targets: r = w ⊙ Log(R_L R_off R_targetᵀ), 3 rows, J 3 x T.
 * @param offsets R_off as a quaternion (x, y, z, w) per factor, or null for the identity.
 * @param targets World orientations as quaternions, 4 floats per factor.
 */
inline Status LinearizeLinkOrientation(const ArticulationView &v, const FactorItems &items,
                                       const int *links, const float *offsets, const float *targets,
                                       const float *weights, cudaStream_t stream) {
  return detail::LinkTarget<LinkTargetRows::kOrientation>(v, items, links, offsets, targets,
                                                          weights, stream);
}

/**
 * @brief Link pose targets: position rows then orientation rows (6), J 6 x T.
 * @param offsets Frame offset on the link, 7 floats per factor (p, quaternion), or null.
 * @param targets World poses, 7 floats per factor (position, quaternion).
 * @param weights 6 per factor, or null.
 */
inline Status LinearizeLinkPose(const ArticulationView &v, const FactorItems &items,
                                const int *links, const float *offsets, const float *targets,
                                const float *weights, cudaStream_t stream) {
  return detail::LinkTarget<LinkTargetRows::kPose>(v, items, links, offsets, targets, weights,
                                                   stream);
}

/**
 * @brief Posture: r = w ⊙ (joint_q ⊖ target), T rows, J T x T (block diagonal).
 * @param targets C floats (a joint_q) per factor.
 * @param weights T per factor, or null.
 */
inline Status LinearizePosture(const ArticulationView &v, const FactorItems &items,
                               const float *targets, const float *weights, cudaStream_t stream) {
  if (items.num_items <= 0 || items.num_factors <= 0 || v.num_dofs == 0) {
    return Status::kSuccess;
  }
  if (targets == nullptr) {
    return Status::kInvalidValue;
  }
  const size_t n = static_cast<size_t>(items.num_items);
  float *jacobians = items.jacobians;
  auto launch = [&](auto group) {
    constexpr int G = decltype(group)::value;
    const unsigned blocks = cunls::kernels::detail::GridSize(n * G, kKinematicsBlock);
    if (jacobians != nullptr) {
      PostureKernel<G, true><<<blocks, kKinematicsBlock, 0, stream>>>(
          v, targets, weights, items.state_pointers, items.residuals, jacobians, items.num_items,
          items.factor_ids, items.num_factors);
    } else {
      PostureKernel<G, false><<<blocks, kKinematicsBlock, 0, stream>>>(
          v, targets, weights, items.state_pointers, items.residuals, nullptr, items.num_items,
          items.factor_ids, items.num_factors);
    }
  };
  if (jacobians == nullptr) {
    launch(std::integral_constant<int, 1>());  // residuals only: one thread per item
  } else if (v.num_dofs <= 8) {
    launch(std::integral_constant<int, 8>());
  } else if (v.num_dofs <= 16) {
    launch(std::integral_constant<int, 16>());
  } else {
    launch(std::integral_constant<int, 32>());
  }
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

/**
 * @brief Mimic joints: r = q_m - (a + b q_r), 1 row, J 1 x T.
 * @param mimic_dofs, reference_dofs One DOF each per factor.
 * @param coefficients (a, b) per factor.
 */
inline Status LinearizeMimicJoint(const ArticulationView &v, const FactorItems &items,
                                  const int *mimic_dofs, const int *reference_dofs,
                                  const float *coefficients, cudaStream_t stream) {
  if (items.num_items <= 0 || items.num_factors <= 0) {
    return Status::kSuccess;
  }
  if (mimic_dofs == nullptr || reference_dofs == nullptr || coefficients == nullptr) {
    return Status::kInvalidValue;
  }
  const size_t n = static_cast<size_t>(items.num_items);
  const unsigned blocks = cunls::kernels::detail::GridSize(n * kMimicJointGroup, kKinematicsBlock);
  if (items.jacobians != nullptr) {
    MimicJointKernel<true><<<blocks, kKinematicsBlock, 0, stream>>>(
        v, mimic_dofs, reference_dofs, coefficients, items.state_pointers, items.residuals,
        items.jacobians, items.num_items, items.factor_ids, items.num_factors);
  } else {
    MimicJointKernel<false><<<blocks, kKinematicsBlock, 0, stream>>>(
        v, mimic_dofs, reference_dofs, coefficients, items.state_pointers, items.residuals, nullptr,
        items.num_items, items.factor_ids, items.num_factors);
  }
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

/**
 * @brief Link-frame wrapper, step 1 of 3: writes the link-frame views of every item into
 * `frames` and the inner factor's state pointers into `inner_pointers` (GatherLinkFramesKernel).
 * Step 2 is the caller's: evaluate the inner factor at `inner_pointers` (its Jacobians into
 * an m x map.inner_cols scratch per item); step 3 is CarryLinkFrameJacobians.
 * items.state_pointers has map.num_outer pointers per item; items.residuals and
 * items.jacobians are not used.
 * @param topology_links map.num_frame_slots links per factor (-1: the world).
 * @param frame_offsets 7 floats (p, quaternion x, y, z, w) per factor and frame slot, or null.
 * @param frames Scratch: num_items * map.num_frame_slots * kLinkFrameFloats floats.
 * @param inner_pointers Scratch: num_items * map.num_inner pointers.
 */
inline Status GatherLinkFrames(const ArticulationView &v, const LinkFrameSlotMap &map,
                               const FactorItems &items, const int *topology_links,
                               const float *frame_offsets, float *frames, float **inner_pointers,
                               cudaStream_t stream) {
  if (items.num_items <= 0 || items.num_factors <= 0) {
    return Status::kSuccess;
  }
  if (topology_links == nullptr || frames == nullptr || inner_pointers == nullptr) {
    return Status::kInvalidValue;
  }
  const unsigned blocks = cunls::kernels::detail::GridSize(items.num_items, kKinematicsBlock);
  GatherLinkFramesKernel<><<<blocks, kKinematicsBlock, 0, stream>>>(
      v, map, topology_links, frame_offsets, items.state_pointers, frames, inner_pointers,
      items.num_items, items.factor_ids, items.num_factors);
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

/**
 * @brief Link-frame wrapper, step 3 of 3: carries the inner factor's Jacobians
 * (`inner_jacobians`, m x map.inner_cols per item) to items.jacobians (m x map.outer_cols per
 * item: the instance's DOFs, then the passed-through slots), CarryLinkFrameJacobianKernel.
 * Nothing to do when items.jacobians is null or map.outer_cols is 0.
 * @param m Residual rows per item.
 * @param frames The views GatherLinkFrames wrote.
 */
inline Status CarryLinkFrameJacobians(const ArticulationView &v, const LinkFrameSlotMap &map, int m,
                                      const FactorItems &items, const int *topology_links,
                                      const float *frames, const float *inner_jacobians,
                                      cudaStream_t stream) {
  if (items.num_items <= 0 || items.num_factors <= 0) {
    return Status::kSuccess;
  }
  // No output columns (a zero-DOF topology whose inner slots are all frame slots): nothing to
  // carry, and a zero-size launch would fail.
  if (items.jacobians == nullptr || map.outer_cols == 0) {
    return Status::kSuccess;
  }
  if (topology_links == nullptr || frames == nullptr) {
    return Status::kInvalidValue;
  }
  const size_t threads = static_cast<size_t>(items.num_items) * static_cast<size_t>(map.outer_cols);
  CarryLinkFrameJacobianKernel<>
      <<<cunls::kernels::detail::GridSize(threads, kKinematicsBlock), kKinematicsBlock, 0,
         stream>>>(v, map, m, topology_links, items.state_pointers, frames, inner_jacobians,
                   items.jacobians, items.num_items, items.factor_ids, items.num_factors);
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

}  // namespace factor
}  // namespace kernels
}  // namespace cunls
