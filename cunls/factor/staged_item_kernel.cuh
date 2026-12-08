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
 * @file staged_item_kernel.cuh
 * @brief One kernel for factors whose whole linearization is one per-item function (the Lie
 * priors and betweens: cunlsdx's *PriorLinearize / *BetweenLinearize). Each thread linearizes its
 * item into a shared-memory stage; the warp then stores its items' residuals and Jacobians, which
 * are contiguous runs in the FactorItems layout, with coalesced stores. No scratch buffer, one
 * launch, and the per-item Jacobian rows are never written with a stride.
 *
 * An Op describes the factor:
 *   static constexpr int kStates;       // states per item
 *   static constexpr int kMeasurement;  // floats per measurement
 *   static constexpr int kResiduals;    // m
 *   static constexpr int kColumns;      // J (sum of the states' tangent sizes)
 *   static constexpr bool kJacobian;    // false: this kernel writes residuals only (the Jacobian
 *                                       // has its own kernel)
 *   __device__ static void Run(float const *const *states, const float *measurement,
 *                              float *r, float *J);   // J null: residual only
 */

#pragma once

#include <cuda_runtime.h>

#include <type_traits>

#include "cunls/common/kernel_status.h"
#include "cunls/factor/factor_items.h"

namespace cunls {
namespace kernels {
namespace factor {
namespace detail {

/** Stage geometry of an Op: floats per item (odd stride: no bank conflicts) and warps per block. */
template <class Op, bool kWithJacobian>
struct StagedLayout {
  static constexpr int kOut = Op::kResiduals + (kWithJacobian ? Op::kResiduals * Op::kColumns : 0);
  static constexpr int kStride = kOut | 1;
  /// At most 40 KB of static shared memory per block, 1 to 8 warps.
  static constexpr int kWarpsRaw = (40 * 1024) / (32 * kStride * 4);
  static constexpr int kWarps = kWarpsRaw < 1 ? 1 : (kWarpsRaw > 8 ? 8 : kWarpsRaw);
};

template <class Op, bool kWithJacobian>
__global__ void __launch_bounds__(32 * StagedLayout<Op, kWithJacobian>::kWarps)
    StagedItemKernel(::cunls::FactorItems items, const float *__restrict__ measurements) {
  using Layout = StagedLayout<Op, kWithJacobian>;
  constexpr int m = Op::kResiduals;
  constexpr int mj = Op::kResiduals * Op::kColumns;
  __shared__ float stage[Layout::kWarps][32 * Layout::kStride];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  // The warp's first item, compared in 64 bits: the last, rounded-up warp of a launch near
  // INT_MAX items starts past INT_MAX. Whole warps return, so the shuffles stay warp-uniform.
  const size_t first_wide = (static_cast<size_t>(blockIdx.x) * Layout::kWarps + warp) * 32;
  if (first_wide >= static_cast<size_t>(items.num_items)) {
    return;
  }
  const int first = static_cast<int>(first_wide);
  const int t = first + lane;
  const int count = items.num_items - first < 32 ? items.num_items - first : 32;
  float *s = stage[warp] + lane * Layout::kStride;
  if (lane < count) {
    Op::Run(items.state_pointers + static_cast<size_t>(Op::kStates) * t,
            measurements + static_cast<size_t>(items.Factor(t)) * Op::kMeasurement, s,
            kWithJacobian ? s + m : nullptr);
  }
  __syncwarp();
  const float *src = stage[warp];
  float *res = items.residuals + static_cast<size_t>(first) * m;
  for (int k = lane; k < count * m; k += 32) {
    res[k] = src[(k / m) * Layout::kStride + k % m];
  }
  if constexpr (kWithJacobian) {
    float *jac = items.jacobians + static_cast<size_t>(first) * mj;
    for (int k = lane; k < count * mj; k += 32) {
      jac[k] = src[(k / mj) * Layout::kStride + m + k % mj];
    }
  }
}

/**
 * Linearizes every item of `items` with Op: residuals always, the Jacobian too when
 * items.jacobians is set and Op::kJacobian.
 */
template <class Op>
Status LaunchStagedItems(const ::cunls::FactorItems &items, const float *measurements,
                         cudaStream_t stream) {
  if (items.num_items <= 0 || items.num_factors <= 0) {
    return Status::kSuccess;
  }
  if (measurements == nullptr || items.residuals == nullptr) {
    return Status::kInvalidValue;
  }
  auto launch = [&](auto with_jacobian) {
    constexpr bool kJ = decltype(with_jacobian)::value;
    constexpr int warps = StagedLayout<Op, kJ>::kWarps;
    const unsigned blocks = cunls::kernels::detail::GridSize(static_cast<size_t>(items.num_items),
                                                             static_cast<size_t>(32 * warps));
    StagedItemKernel<Op, kJ><<<blocks, 32 * warps, 0, stream>>>(items, measurements);
  };
  bool done = false;
  if constexpr (Op::kJacobian) {
    if (items.jacobians != nullptr) {
      launch(std::integral_constant<bool, true>());
      done = true;
    }
  }
  if (!done) {
    launch(std::integral_constant<bool, false>());
  }
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

}  // namespace detail
}  // namespace factor
}  // namespace kernels
}  // namespace cunls
