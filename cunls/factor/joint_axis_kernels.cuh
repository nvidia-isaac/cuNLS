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
 * (cunlsdx/core/items.h; two SE(3) states per item) on `stream` without host
 * synchronization and returns a Status. `axes`: 3 floats per factor. No scratch.
 */

#pragma once

#include <cuda_runtime.h>

#include "cunls/common/kernel_status.h"
#include "cunlsdx/core/items.h"
#include "cunlsdx/factor/joint_axis.cuh"

namespace cunls {
namespace kernels {
using namespace ::cunlsdx;
namespace factor {
using namespace ::cunlsdx::factor;

namespace detail {
namespace joint_axis {

constexpr int kBlock = 128;  ///< threads per block

/** One thread per item: Item is SE3AxisAlignmentItem or SE3AxisOffsetItem. */
template <void (*Item)(int, int, const float *, float const *const *, float *, float *)>
__global__ void AxisKernel(const float *__restrict__ axes,
                           float const *const *__restrict__ state_pointers,
                           float *__restrict__ residuals, float *__restrict__ jacobians,
                           int num_items, const int *__restrict__ factor_ids, int num_factors) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= num_items) return;
  // Through the restrict-qualified factor_ids: read-only loads.
  const int f = FactorItems{num_items, num_factors, factor_ids}.Factor(t);
  Item(t, f, axes, state_pointers, residuals, jacobians);
}

/** Launches AxisKernel<Item> over the items. */
template <void (*Item)(int, int, const float *, float const *const *, float *, float *)>
Status Launch(const FactorItems &items, const float *axes, cudaStream_t stream) {
  if (items.num_items <= 0 || items.num_factors <= 0) return Status::kSuccess;
  if (axes == nullptr) return Status::kInvalidValue;
  AxisKernel<Item>
      <<<cunls::kernels::detail::GridSize(items.num_items, kBlock), kBlock, 0, stream>>>(
          axes, items.state_pointers, items.residuals, items.jacobians, items.num_items,
          items.factor_ids, items.num_factors);
  CUNLS_KERNELS_CUDA(cudaPeekAtLastError());
  return Status::kSuccess;
}

}  // namespace joint_axis
}  // namespace detail

/** @brief Axis alignment (SE3AxisAlignmentItem): 3 residuals, 3 x 12 Jacobian per item. */
inline Status LinearizeSE3AxisAlignment(const FactorItems &items, const float *axes,
                                        cudaStream_t stream) {
  return detail::joint_axis::Launch<SE3AxisAlignmentItem>(items, axes, stream);
}

/** @brief Axis offset (SE3AxisOffsetItem): 2 residuals, 2 x 12 Jacobian per item. */
inline Status LinearizeSE3AxisOffset(const FactorItems &items, const float *axes,
                                     cudaStream_t stream) {
  return detail::joint_axis::Launch<SE3AxisOffsetItem>(items, axes, stream);
}

}  // namespace factor
}  // namespace kernels
}  // namespace cunls
