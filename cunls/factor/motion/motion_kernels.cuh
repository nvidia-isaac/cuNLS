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
 * @file motion_kernels.cuh
 * @brief Linearize the constant-velocity and constant-acceleration motion priors
 * of SO(2), SO(3), SE(2) and SE(3) (residuals and Jacobian: cunlsdx/factor/motion.cuh).
 * One fused kernel per group and order; no scratch. Evaluates the items of `items`
 * (cunlsdx/core/items.h; B = 4 states per item for velocity, 6 for acceleration) on
 * `stream` without host synchronization and returns a Status.
 *
 * `dt` holds the N per-factor time steps (one float each). `items.residuals` is required.
 */

#pragma once

#include <cuda_runtime.h>

#include "cunls/common/kernel_status.h"
#include "cunlsdx/core/items.h"
#include "cunlsdx/factor/motion.cuh"

namespace cunls {
namespace kernels {
using namespace ::cunlsdx;
namespace factor {
using namespace ::cunlsdx::factor;

namespace motion_detail {

constexpr int kWarpsPerBlock = 4;
constexpr int kBlockSize = 32 * kWarpsPerBlock;

/** One thread per item, 32 consecutive items per warp (MotionPriorWarp). */
template <class G, int kOrder, bool kJacobian>
__global__ void __launch_bounds__(kBlockSize)
    MotionPriorKernel(FactorItems items, const float *__restrict__ dt_ptr) {
  using Shape = MotionPriorShape<G, kOrder>;
  __shared__ float stage_all[kWarpsPerBlock * Shape::kStageFloats];
  // Restrict-qualified here, in the kernel (qualifiers on the inlined function's parameters do
  // not carry over).
  float const *const *__restrict__ state_pointers = items.state_pointers;
  float *__restrict__ residuals = items.residuals;
  float *__restrict__ jacobians = items.jacobians;
  const int warp = threadIdx.x >> 5;
  float *stage = stage_all + warp * Shape::kStageFloats;
  const int warp_first = blockIdx.x * kBlockSize + warp * 32;
  MotionPriorWarp<G, kOrder, kJacobian>(items, dt_ptr, state_pointers, residuals, jacobians,
                                        warp_first, stage);
}

}  // namespace motion_detail

/**
 * @brief Motion prior of group G (MotionSO2, MotionSO3, MotionSE2, MotionSE3) and order kOrder
 * (2: constant velocity, 3: constant acceleration): kOrder D residuals, a kOrder D x 2 kOrder D
 * Jacobian per item.
 */
template <class G, int kOrder>
inline Status LinearizeMotionPrior(const FactorItems &items, const float *dt, cudaStream_t stream) {
  static_assert(kOrder == 2 || kOrder == 3, "kOrder: 2 (velocity) or 3 (acceleration)");
  if (items.num_items <= 0 || items.num_factors <= 0) return Status::kSuccess;
  if (dt == nullptr || items.residuals == nullptr) return Status::kInvalidValue;
  const unsigned blocks =
      cunls::kernels::detail::GridSize(items.num_items, motion_detail::kBlockSize);
  if (items.jacobians != nullptr) {
    motion_detail::MotionPriorKernel<G, kOrder, true>
        <<<blocks, motion_detail::kBlockSize, 0, stream>>>(items, dt);
  } else {
    motion_detail::MotionPriorKernel<G, kOrder, false>
        <<<blocks, motion_detail::kBlockSize, 0, stream>>>(items, dt);
  }
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

}  // namespace factor
}  // namespace kernels
}  // namespace cunls
