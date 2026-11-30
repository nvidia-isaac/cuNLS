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
 * @file prior_kernels.cuh
 * @brief Linearize prior factors, r = Log(Z⁻¹ X), J = J_r⁻¹(r) (vectors:
 * r = x - z, J = I). Each function evaluates the items of `items` (cunlsdx/core/items.h)
 * on `stream` without host synchronization and returns a Status.
 *
 * `measurements` holds the N measured elements, row-major, one after another (ambient floats
 * each: SO(2) 4, SO(3) 9, SE(2) 9, Sim(2) 9, SE(3) 16, Sim(3) 16, SL(4) 16). The Lie-group
 * priors other than SO(2) need `scratch` for the errors E: n times the ambient floats of the
 * group, 16-byte aligned.
 */

#pragma once

#include <cuda_runtime.h>

#include "cunls/common/kernel_status.h"
#include "cunls/factor/staged_item_kernel.cuh"
#include "cunlsdx/core/items.h"
#include "cunlsdx/factor/prior.cuh"

namespace cunls {
namespace kernels {
using namespace ::cunlsdx;
namespace factor {
using namespace ::cunlsdx::factor;

namespace detail {

constexpr int kPriorBlock = 256;

/**
 * Vector prior, one thread per output float (coalesced): Jacobian entry k of the n d x d
 * identities, and for k < n d residual k = x - z. Either output may be null.
 */
template <int kUnused = 0>
__global__ void VectorPriorKernel(FactorItems items, const float *observations, int dim) {
  const size_t k = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  const size_t n = static_cast<size_t>(items.num_items);
  if (items.residuals != nullptr && k < n * dim) {  // null: a Jacobian-only evaluation
    const int t = static_cast<int>(k / dim), i = static_cast<int>(k % dim);
    items.residuals[k] = items.state_pointers[t][i] - observations[items.Factor(t) * dim + i];
  }
  if (items.jacobians != nullptr && k < n * dim * dim) {
    const int e = static_cast<int>(k % (dim * dim));
    items.jacobians[k] = e / dim == e % dim ? 1.f : 0.f;
  }
}

template <int kUnused = 0>
__global__ void SO2PriorKernel(FactorItems items, const float *observations) {
  const int t = threadIdx.x + blockIdx.x * blockDim.x;
  if (t < items.num_items) SO2PriorItem(items, t, observations);
}

inline bool Empty(const FactorItems &items) {
  return items.num_items <= 0 || items.num_factors <= 0;
}

inline unsigned Grid(const FactorItems &items) {
  return cunls::kernels::detail::GridSize(items.num_items, kPriorBlock);
}

/** The 15 x 15 identity Jacobians of n SL(4) priors, one thread per float (coalesced). */
template <int kUnused = 0>
__global__ void IdentityJacobianKernel(size_t total, float *jacobians) {
  const size_t k = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (k < total) jacobians[k] = (k % 225) % 16 == 0 ? 1.f : 0.f;
}

/**
 * A Lie-group prior as a staged-item Op (staged_item_kernel.cuh): Linearize is one of cuNLSDx's
 * *PriorLinearize (state X, measurement Z, residual r, Jacobian J or null).
 */
template <void (*Linearize)(const float *, const float *, float *, float *), int kAmbient,
          int kTangent, bool kWithJacobian = true>
struct PriorOp {
  static constexpr int kStates = 1;
  static constexpr int kMeasurement = kAmbient;
  static constexpr int kResiduals = kTangent;
  static constexpr int kColumns = kTangent;
  static constexpr bool kJacobian = kWithJacobian;
  __device__ static void Run(float const *const *states, const float *z, float *r, float *J) {
    Linearize(states[0], z, r, J);
  }
};

}  // namespace detail

/** @brief Vector prior of dimension @p dim: r = x - z, J = I. */
inline Status LinearizeVectorPrior(const FactorItems &items, const float *measurements, int dim,
                                   cudaStream_t stream) {
  if (detail::Empty(items)) return Status::kSuccess;
  const size_t outputs =
      static_cast<size_t>(items.num_items) * dim * (items.jacobians != nullptr ? dim : 1);
  detail::VectorPriorKernel<><<<cunls::kernels::detail::GridSize(outputs, detail::kPriorBlock),
                                detail::kPriorBlock, 0, stream>>>(items, measurements, dim);
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

/** @brief SO(2) prior: r = Log(Zᵀ X) (1 float), J = 1. No scratch. */
inline Status LinearizeSO2Prior(const FactorItems &items, const float *measurements,
                                cudaStream_t stream) {
  if (detail::Empty(items)) return Status::kSuccess;
  detail::SO2PriorKernel<>
      <<<detail::Grid(items), detail::kPriorBlock, 0, stream>>>(items, measurements);
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

// The Lie-group priors: one staged kernel each (residual and Jacobian per thread through
// shared memory, coalesced stores; staged_item_kernel.cuh).

/** @brief SO(3) prior: r in R^3, J 3 x 3. */
inline Status LinearizeSO3Prior(const FactorItems &items, const float *measurements,
                                cudaStream_t stream) {
  return detail::LaunchStagedItems<detail::PriorOp<SO3PriorLinearize, 9, 3>>(items, measurements,
                                                                             stream);
}

/** @brief SE(2) prior: r = [v_x, v_y, θ], J 3 x 3. */
inline Status LinearizeSE2Prior(const FactorItems &items, const float *measurements,
                                cudaStream_t stream) {
  return detail::LaunchStagedItems<detail::PriorOp<SE2PriorLinearize, 9, 3>>(items, measurements,
                                                                             stream);
}

/** @brief SE(3) prior: r = [φ, ρ], J 6 x 6. */
inline Status LinearizeSE3Prior(const FactorItems &items, const float *measurements,
                                cudaStream_t stream) {
  return detail::LaunchStagedItems<detail::PriorOp<SE3PriorLinearize, 16, 6>>(items, measurements,
                                                                              stream);
}

/** @brief Sim(2) prior: r = [u, θ, λ] (4 floats), J 4 x 4. */
inline Status LinearizeSim2Prior(const FactorItems &items, const float *measurements,
                                 cudaStream_t stream) {
  return detail::LaunchStagedItems<detail::PriorOp<Sim2PriorLinearize, 9, 4>>(items, measurements,
                                                                              stream);
}

/** @brief Sim(3) prior: r = [w, u, λ] (7 floats), J 7 x 7. */
inline Status LinearizeSim3Prior(const FactorItems &items, const float *measurements,
                                 cudaStream_t stream) {
  return detail::LaunchStagedItems<detail::PriorOp<Sim3PriorLinearize, 16, 7>>(items, measurements,
                                                                               stream);
}

/**
 * @brief SL(4) prior: r in R^15, J = I (15 x 15). The residuals take the staged kernel; the
 * identities, 225 floats an item, a flat coalesced fill.
 */
inline Status LinearizeSL4Prior(const FactorItems &items, const float *measurements,
                                cudaStream_t stream) {
  CUNLS_KERNELS_RETURN_IF_ERROR(
      (detail::LaunchStagedItems<detail::PriorOp<SL4PriorLinearize, 16, 15, false>>(
          items, measurements, stream)));
  if (detail::Empty(items) || items.jacobians == nullptr) return Status::kSuccess;
  const size_t total = static_cast<size_t>(items.num_items) * 225;
  detail::IdentityJacobianKernel<><<<cunls::kernels::detail::GridSize(total, detail::kPriorBlock),
                                     detail::kPriorBlock, 0, stream>>>(total, items.jacobians);
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

}  // namespace factor
}  // namespace kernels
}  // namespace cunls
