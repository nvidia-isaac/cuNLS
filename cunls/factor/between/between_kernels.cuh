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
 * @file between_kernels.cuh
 * @brief Linearize between factors of two states L, R and a measured relative
 * element Δ: r = Log(Δ L⁻¹ R) (vectors: r = left - right - δ; zero at L = R Δ), with the
 * Jacobian [∂r/∂L | ∂r/∂R] under right perturbation. Each function evaluates the items of
 * `items` (cunls/factor/factor_items.h; B = 2 states per item) on `stream` without host
 * synchronization and returns a Status.
 *
 * `measurements` holds the N measured elements Δ, row-major, one after another (ambient floats
 * each: SO(2) 4, SO(3) 9, SE(2) 9, Sim(2) 9, SE(3) 16, Sim(3) 16, SL(4) 16). The Lie-group
 * between factors need `scratch` for the errors E = Δ L⁻¹ R: n times the ambient floats of the
 * group. The Jacobian kernels read the residuals, so `items.residuals` must be set.
 */

#pragma once

#include <cuda_runtime.h>

#include "cunls/common/kernel_status.h"
#include "cunls/factor/factor_items.h"
#include "cunls/factor/staged_item_kernel.cuh"
#include "cunlsdx/factor/between.cuh"

namespace cunls {
namespace kernels {
namespace dx = ::cunlsdx;
namespace factor {

namespace between_detail {

constexpr int kBetweenBlock = 256;

/**
 * Vector between, one thread per output float (coalesced): Jacobian entry k of the n d x 2d
 * blocks [I, -I], and for k < n d residual k = l - r - δ.
 */
template <int kUnused = 0>
__global__ void VectorBetweenKernel(FactorItems items, const float *deltas, int dim) {
  const size_t k = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  const size_t n = static_cast<size_t>(items.num_items);
  if (k < n * dim) {
    const int t = static_cast<int>(k / dim), i = static_cast<int>(k % dim);
    items.residuals[k] = items.state_pointers[2 * t][i] - items.state_pointers[2 * t + 1][i] -
                         deltas[items.Factor(t) * dim + i];
  }
  if (items.jacobians != nullptr && k < n * dim * 2 * dim) {
    const int e = static_cast<int>(k % (2 * dim * dim));
    const int row = e / (2 * dim), col = e % (2 * dim);
    items.jacobians[k] = col == row ? 1.f : (col == row + dim ? -1.f : 0.f);
  }
}

/// SL(4) Jacobian kernel: warps per block; each warp takes two items (a half-warp each).
constexpr int kSL4JacobianWarps = 8;

/**
 * SL(4) between Jacobians [-Ad(Δ) | I] (15 x 30): a half-warp per item, lane j < 15 computes
 * column j of Ad(Δ) (cuNLSDx's detail::SL4BetweenJacobianColumn, its building block) into the
 * warp's stage; the warp then stores its two items' 900 contiguous floats coalesced.
 */
template <int kUnused = 0>
__global__ void __launch_bounds__(32 * kSL4JacobianWarps)
    SL4BetweenJacobianKernel(FactorItems items, const float *__restrict__ deltas) {
  __shared__ float stage[kSL4JacobianWarps][2 * 450];
  // Δ and Δ⁻¹ of the warp's two items in shared memory: the basis indices are runtime values,
  // and indexing registers with them would put Δ in local memory.
  __shared__ float delta[kSL4JacobianWarps][2][2][16];
  __shared__ int invertible[kSL4JacobianWarps][2];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int first = (blockIdx.x * kSL4JacobianWarps + warp) * 2;
  if (first >= items.num_items) {
    return;
  }
  const int count = items.num_items - first < 2 ? items.num_items - first : 2;
  const int half = lane / 16, col = lane % 16;
  float *T = delta[warp][half][0], *Tinv = delta[warp][half][1];
  if (half < count) {
    T[col] = deltas[static_cast<size_t>(items.Factor(first + half)) * 16 + col];
  }
  __syncwarp();
  if (half < count && col == 0) {
    float Ti[16];
    const bool ok = dx::lie::detail::Mat4Inverse(T, Ti);
    invertible[warp][half] = ok ? 1 : 0;
    // Mat4Inverse leaves Ti unwritten when it fails; the fallback then never reads Δ⁻¹.
    if (ok) {
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        Tinv[k] = Ti[k];
      }
    }
  }
  __syncwarp();
  if (half < count && col < 15) {
    dx::factor::detail::SL4BetweenJacobianColumn(T, Tinv, invertible[warp][half] != 0, col,
                                                 stage[warp] + half * 450);
  }
  __syncwarp();
  float *dst = items.jacobians + static_cast<size_t>(first) * 450;
  for (int k = lane; k < count * 450; k += 32) {
    dst[k] = stage[warp][k];
  }
}

inline bool Empty(const FactorItems &items) {
  return items.num_items <= 0 || items.num_factors <= 0;
}

/**
 * A Lie-group between factor as a staged-item Op (staged_item_kernel.cuh): Linearize is one of
 * cuNLSDx's *BetweenLinearize (states L, R, measurement Δ, residual r, Jacobian J or null).
 */
template <void (*Linearize)(const float *, const float *, const float *, float *, float *),
          int kAmbient, int kTangent, bool kWithJacobian = true>
struct BetweenOp {
  static constexpr int kStates = 2;
  static constexpr int kMeasurement = kAmbient;
  static constexpr int kResiduals = kTangent;
  static constexpr int kColumns = 2 * kTangent;
  static constexpr bool kJacobian = kWithJacobian;
  __device__ static void Run(float const *const *states, const float *D, float *r, float *J) {
    Linearize(states[0], states[1], D, r, J);
  }
};

}  // namespace between_detail

/**
 * @brief Vector between factor of dimension @p dim: r = l - r - δ, J = [I, -I]. No scratch;
 * `items.residuals` required.
 */
inline Status LinearizeVectorBetween(const FactorItems &items, const float *measurements, int dim,
                                     cudaStream_t stream) {
  if (between_detail::Empty(items)) {
    return Status::kSuccess;
  }
  const size_t outputs =
      static_cast<size_t>(items.num_items) * dim * (items.jacobians != nullptr ? 2 * dim : 1);
  between_detail::VectorBetweenKernel<>
      <<<cunls::kernels::detail::GridSize(outputs, between_detail::kBetweenBlock),
         between_detail::kBetweenBlock, 0, stream>>>(items, measurements, dim);
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

// The Lie-group betweens: one staged kernel each (residual and Jacobian per thread through shared
// memory, coalesced stores; staged_item_kernel.cuh).

/** @brief SO(2) between: r = Log(Δ Lᵀ R) (1 float), J = [-1, 1]. */
inline Status LinearizeSO2Between(const FactorItems &items, const float *measurements,
                                  cudaStream_t stream) {
  return detail::LaunchStagedItems<
      between_detail::BetweenOp<dx::factor::SO2BetweenLinearize, 4, 1>>(items, measurements,
                                                                        stream);
}

/** @brief SO(3) between: r = Log(Δ Lᵀ R), J = [-J_l⁻¹(r) Δ | J_r⁻¹(r)] (3 x 6). */
inline Status LinearizeSO3Between(const FactorItems &items, const float *measurements,
                                  cudaStream_t stream) {
  return detail::LaunchStagedItems<
      between_detail::BetweenOp<dx::factor::SO3BetweenLinearize, 9, 3>>(items, measurements,
                                                                        stream);
}

/** @brief SE(2) between: r = Log(Δ L⁻¹ R) = [v, θ], J 3 x 6. */
inline Status LinearizeSE2Between(const FactorItems &items, const float *measurements,
                                  cudaStream_t stream) {
  return detail::LaunchStagedItems<
      between_detail::BetweenOp<dx::factor::SE2BetweenLinearize, 9, 3>>(items, measurements,
                                                                        stream);
}

/** @brief SE(3) between: r = Log(Δ L⁻¹ R) = [φ, ρ], J = [-J_l⁻¹(r) Ad(Δ) | J_r⁻¹(r)] (6 x 12). */
inline Status LinearizeSE3Between(const FactorItems &items, const float *measurements,
                                  cudaStream_t stream) {
  return detail::LaunchStagedItems<
      between_detail::BetweenOp<dx::factor::SE3BetweenLinearize, 16, 6>>(items, measurements,
                                                                         stream);
}

/** @brief Sim(2) between: r = Log(Δ L⁻¹ R) = [u, θ, λ], J 4 x 8. */
inline Status LinearizeSim2Between(const FactorItems &items, const float *measurements,
                                   cudaStream_t stream) {
  return detail::LaunchStagedItems<
      between_detail::BetweenOp<dx::factor::Sim2BetweenLinearize, 9, 4>>(items, measurements,
                                                                         stream);
}

/** @brief Sim(3) between: r = Log(Δ L⁻¹ R) = [w, u, λ], J 7 x 14. */
inline Status LinearizeSim3Between(const FactorItems &items, const float *measurements,
                                   cudaStream_t stream) {
  return detail::LaunchStagedItems<
      between_detail::BetweenOp<dx::factor::Sim3BetweenLinearize, 16, 7>>(items, measurements,
                                                                          stream);
}

/**
 * @brief SL(4) between: r = Log(Δ L⁻¹ R) (15 floats), J = [-Ad(Δ) | I] (15 x 30). The residuals
 * take the staged kernel; the Jacobian, 450 floats an item, a half-warp per item (a column per
 * lane), coalesced.
 */
inline Status LinearizeSL4Between(const FactorItems &items, const float *measurements,
                                  cudaStream_t stream) {
  CUNLS_KERNELS_RETURN_IF_ERROR(
      (detail::LaunchStagedItems<
          between_detail::BetweenOp<dx::factor::SL4BetweenLinearize, 16, 15, false>>(
          items, measurements, stream)));
  if (between_detail::Empty(items) || items.jacobians == nullptr) {
    return Status::kSuccess;
  }
  between_detail::SL4BetweenJacobianKernel<>
      <<<cunls::kernels::detail::GridSize(items.num_items, 2 * between_detail::kSL4JacobianWarps),
         32 * between_detail::kSL4JacobianWarps, 0, stream>>>(items, measurements);
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

}  // namespace factor
}  // namespace kernels
}  // namespace cunls
