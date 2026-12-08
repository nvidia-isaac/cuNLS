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
 * @file clearance_kernels.cuh
 * @brief Linearize the clearance factors of
 * cunlsdx/factor/clearance.cuh. Each function evaluates the items of `items`
 * (cunls/factor/factor_items.h; one pose state per item, one residual) on `stream` without host
 * synchronization and returns a Status. No scratch.
 */

#pragma once

#include <cuda_runtime.h>

#include "cunls/common/kernel_status.h"
#include "cunls/factor/factor_items.h"
#include "cunlsdx/factor/clearance.cuh"

namespace cunls {
namespace kernels {
namespace dx = ::cunlsdx;
namespace factor {

namespace detail {
namespace clearance {

constexpr int kBlock = 128;  ///< threads per block

/**
 * One thread per item; residual and Jacobian staged in shared memory (kStride floats per item,
 * odd) and written with coalesced stores. kJacobian selects the residual-only variant.
 */
template <typename Model, int kStride, bool kJacobian>
__global__ void __launch_bounds__(kBlock)
    ClearanceKernel(Model model, const float *__restrict__ obstacles,
                    float const *const *__restrict__ state_pointers, float *__restrict__ residuals,
                    float *__restrict__ jacobians, int num_items,
                    const int *__restrict__ factor_ids, int num_factors) {
  constexpr int kColumns = Model::kColumns;
  __shared__ float out[kBlock * kStride];
  const int first = blockIdx.x * kBlock;
  const int t = first + threadIdx.x;

  if (t < num_items) {
    // Through the restrict-qualified factor_ids: read-only loads.
    const int f = FactorItems{num_items, num_factors, factor_ids}.Factor(t);
    const float *o = obstacles + Model::kObstacleSize * static_cast<size_t>(f);
    const float *T = state_pointers[t];
    float *row = out + threadIdx.x * kStride;  // residual, then the Jacobian row
    model.Linearize(T, o, row, kJacobian ? row + 1 : nullptr);
  }
  __syncthreads();

  const int count = min(kBlock, num_items - first);
  for (int i = threadIdx.x; i < count; i += kBlock) {
    residuals[first + i] = out[i * kStride];
  }
  if constexpr (kJacobian) {
    for (int i = threadIdx.x; i < count * kColumns; i += kBlock) {
      jacobians[static_cast<size_t>(first) * kColumns + i] =
          out[(i / kColumns) * kStride + 1 + i % kColumns];
    }
  }
}

/** Launches the clearance kernel of `model` (kStride staged floats per item). */
template <int kStride, typename Model>
Status Launch(const Model &model, const FactorItems &items, const float *obstacles,
              cudaStream_t stream) {
  if (items.num_items <= 0 || items.num_factors <= 0) {
    return Status::kSuccess;
  }
  if (obstacles == nullptr) {
    return Status::kInvalidValue;
  }
  const unsigned blocks = cunls::kernels::detail::GridSize(items.num_items, kBlock);
  if (items.jacobians != nullptr) {
    ClearanceKernel<Model, kStride, true><<<blocks, kBlock, 0, stream>>>(
        model, obstacles, items.state_pointers, items.residuals, items.jacobians, items.num_items,
        items.factor_ids, items.num_factors);
  } else {
    ClearanceKernel<Model, kStride, false><<<blocks, kBlock, 0, stream>>>(
        model, obstacles, items.state_pointers, items.residuals, nullptr, items.num_items,
        items.factor_ids, items.num_factors);
  }
  CUNLS_KERNELS_CUDA(cudaPeekAtLastError());
  return Status::kSuccess;
}

}  // namespace clearance
}  // namespace detail

/**
 * @brief SE(2) disk clearance (SE2DiskClearance): `obstacles` 3 floats per factor; 1 residual,
 * 1 x 3 Jacobian per item.
 */
inline Status LinearizeSE2DiskClearance(const FactorItems &items, const float *obstacles,
                                        float margin, cudaStream_t stream) {
  return detail::clearance::Launch<5>(dx::factor::SE2DiskClearance{margin}, items, obstacles,
                                      stream);
}

/**
 * @brief SE(3) sphere clearance (SE3SphereClearance): `obstacles` 4 floats per factor;
 * 1 residual, 1 x 6 Jacobian per item.
 */
inline Status LinearizeSE3SphereClearance(const FactorItems &items, const float *obstacles,
                                          float margin, cudaStream_t stream) {
  return detail::clearance::Launch<7>(dx::factor::SE3SphereClearance{margin}, items, obstacles,
                                      stream);
}

}  // namespace factor
}  // namespace kernels
}  // namespace cunls
