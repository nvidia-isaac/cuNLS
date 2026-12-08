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
 * @file joint_axis_kernels.cuh
 * @brief Linearize the joint-axis factors of
 * cunlsdx/factor/joint_axis.cuh. Each function evaluates the items of `items`
 * (cunls/factor/factor_items.h; two SE(3) states per item) on `stream` without host
 * synchronization and returns a Status. `axes`: 3 floats per factor. No scratch.
 */

#pragma once

#include <cuda_runtime.h>

#include "cunls/common/kernel_status.h"
#include "cunls/factor/factor_items.h"
#include "cunlsdx/factor/joint_axis.cuh"

namespace cunls {
namespace kernels {
namespace dx = ::cunlsdx;
namespace factor {

namespace detail {
namespace joint_axis {

constexpr int kBlock = 128;  ///< threads per block

/**
 * One thread per item: Linearize is cuNLSDx's SE3AxisAlignmentLinearize (kRows = 3) or
 * SE3AxisOffsetLinearize (kRows = 2).
 */
template <void (*Linearize)(const float *, const float *, const float *, float *, float *),
          int kRows>
__global__ void AxisKernel(const float *__restrict__ axes,
                           float const *const *__restrict__ state_pointers,
                           float *__restrict__ residuals, float *__restrict__ jacobians,
                           int num_items, const int *__restrict__ factor_ids, int num_factors) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= num_items) {
    return;
  }
  // Through the restrict-qualified factor_ids: read-only loads.
  const int f = FactorItems{num_items, num_factors, factor_ids}.Factor(t);
  const size_t first_state = 2 * static_cast<size_t>(t);
  Linearize(state_pointers[first_state], state_pointers[first_state + 1], axes + 3 * f,
            residuals + static_cast<size_t>(t) * kRows,
            jacobians != nullptr ? jacobians + static_cast<size_t>(t) * kRows * 12 : nullptr);
}

/** Launches AxisKernel<Linearize, kRows> over the items. */
template <void (*Linearize)(const float *, const float *, const float *, float *, float *),
          int kRows>
Status Launch(const FactorItems &items, const float *axes, cudaStream_t stream) {
  if (items.num_items <= 0 || items.num_factors <= 0) {
    return Status::kSuccess;
  }
  if (axes == nullptr) {
    return Status::kInvalidValue;
  }
  AxisKernel<Linearize, kRows>
      <<<cunls::kernels::detail::GridSize(items.num_items, kBlock), kBlock, 0, stream>>>(
          axes, items.state_pointers, items.residuals, items.jacobians, items.num_items,
          items.factor_ids, items.num_factors);
  CUNLS_KERNELS_CUDA(cudaPeekAtLastError());
  return Status::kSuccess;
}

}  // namespace joint_axis
}  // namespace detail

/** @brief Axis alignment (SE3AxisAlignmentLinearize): 3 residuals, 3 x 12 Jacobian per item. */
inline Status LinearizeSE3AxisAlignment(const FactorItems &items, const float *axes,
                                        cudaStream_t stream) {
  return detail::joint_axis::Launch<dx::factor::SE3AxisAlignmentLinearize, 3>(items, axes, stream);
}

/** @brief Axis offset (SE3AxisOffsetLinearize): 2 residuals, 2 x 12 Jacobian per item. */
inline Status LinearizeSE3AxisOffset(const FactorItems &items, const float *axes,
                                     cudaStream_t stream) {
  return detail::joint_axis::Launch<dx::factor::SE3AxisOffsetLinearize, 2>(items, axes, stream);
}

}  // namespace factor
}  // namespace kernels
}  // namespace cunls
