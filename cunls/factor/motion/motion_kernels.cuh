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
 * (cunls/factor/factor_items.h; B = 4 states per item for velocity, 6 for acceleration) on
 * `stream` without host synchronization and returns a Status.
 *
 * `dt` holds the N per-factor time steps (one float each). `items.residuals` is required.
 */

#pragma once

#include <cuda_runtime.h>

#include "cunls/common/kernel_status.h"
#include "cunls/factor/factor_items.h"
#include "cunlsdx/core/memory.cuh"
#include "cunlsdx/factor/motion.cuh"

namespace cunls {
namespace kernels {
namespace dx = ::cunlsdx;
namespace factor {

namespace motion_detail {

constexpr int kWarpsPerBlock = 4;
constexpr int kBlockSize = 32 * kWarpsPerBlock;

/** Staging row stride (odd: no bank conflicts) and staging floats per warp. */
template <class G, int kOrder>
struct Staging {
  static constexpr int kRowStride = dx::factor::MotionPriorShape<G, kOrder>::kCols | 1;
  static constexpr int kFloats = 32 * kRowStride;
};

/**
 * One thread per item, 32 consecutive items per warp: the residuals and Jacobians of cuNLSDx's
 * MotionPriorLinearize, written one row at a time through the warp's shared-memory stage with
 * coalesced stores (WriteWarpRows). The row loops are fully unrolled so the D x D matrices stay
 * in registers. Lanes past the end only take part in the stores.
 */
template <class G, int kOrder, bool kJacobian>
__global__ void __launch_bounds__(kBlockSize)
    MotionPriorKernel(FactorItems items, const float *__restrict__ dt_ptr) {
  using Shape = dx::factor::MotionPriorShape<G, kOrder>;
  constexpr int D = Shape::kDim;
  constexpr int kRows = Shape::kRows;
  constexpr int kCols = Shape::kCols;
  constexpr int kRowStride = Staging<G, kOrder>::kRowStride;
  __shared__ float stage_all[kWarpsPerBlock * Staging<G, kOrder>::kFloats];
  // Restrict-qualified here, in the kernel (qualifiers on an inlined function's parameters do
  // not carry over).
  float const *const *__restrict__ state_pointers = items.state_pointers;
  float *__restrict__ residuals = items.residuals;
  float *__restrict__ jacobians = items.jacobians;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  float *stage = stage_all + warp * Staging<G, kOrder>::kFloats;
  const int warp_first = blockIdx.x * kBlockSize + warp * 32;
  const int count = min(32, items.num_items - warp_first);
  if (count <= 0) {
    return;  // whole warp past the end
  }
  const int t = warp_first + lane;

  // Inputs (zeros for lanes past the end; their outputs are not written).
  float tw[D] = {}, vel_k[D] = {}, vel_k1[D] = {}, acc_k[D] = {}, acc_k1[D] = {};
  float dt = 0.f;
  if (lane < count) {
    float const *const *s = state_pointers + 2 * kOrder * static_cast<size_t>(t);
    G::Twist(s[0], s[1], tw);
#pragma unroll
    for (int i = 0; i < D; ++i) {
      vel_k[i] = s[2][i];
      vel_k1[i] = s[3][i];
      if constexpr (kOrder == 3) {
        acc_k[i] = s[4][i];
        acc_k1[i] = s[5][i];
      }
    }
    dt = dt_ptr[items.Factor(t)];
  }

  // Residual.
  float Jli[D * D];
  G::LeftInverse(tw, Jli);
  float res[kRows];
  dx::factor::detail::MotionPriorResidual<D, kOrder>(tw, Jli, vel_k, vel_k1, acc_k, acc_k1, dt,
                                                     res);
  dx::WriteWarpRows<kCols, kRowStride>(stage, lane, res, kRows, count,
                                       residuals + static_cast<size_t>(warp_first) * kRows, kRows);
  if constexpr (!kJacobian) {
    return;
  }

  // Jacobian, one row at a time.
  float Jri[D * D];
  G::RightInverse(tw, Jri);
  float *jac_base = jacobians + static_cast<size_t>(warp_first) * kRows * kCols;
  float row[kCols];
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    dx::factor::detail::MotionPriorJacobianRow<D, kOrder>(r, Jli, Jri, dt, row);
    dx::WriteWarpRows<kCols, kRowStride>(stage, lane, row, kCols, count, jac_base + r * kCols,
                                         kRows * kCols);
  }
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
  if (items.num_items <= 0 || items.num_factors <= 0) {
    return Status::kSuccess;
  }
  if (dt == nullptr || items.residuals == nullptr) {
    return Status::kInvalidValue;
  }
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
