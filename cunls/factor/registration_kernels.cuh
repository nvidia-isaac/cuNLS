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
 * @file registration_kernels.cuh
 * @brief Linearize the registration factors of
 * cunlsdx/factor/registration.cuh. Each function evaluates the items of `items`
 * (cunls/factor/factor_items.h; one SE(3) state per item) on `stream` without host
 * synchronization and returns a Status. Points and normals: 3 floats per factor. No scratch.
 */

#pragma once

#include <cuda_runtime.h>

#include "cunls/common/kernel_status.h"
#include "cunls/factor/factor_items.h"
#include "cunlsdx/factor/registration.cuh"

namespace cunls {
namespace kernels {
namespace dx = ::cunlsdx;
namespace factor {

namespace detail {
namespace registration {

constexpr int kBlock = 256;  ///< threads per block

/** The 3 floats of factor f in a per-factor array of points or normals. */
__device__ __forceinline__ const float *FactorPoint(const float *points, int f) {
  return points + static_cast<size_t>(f) * 3;
}

/** One thread per item (PointToPointLinearize). */
template <int kUnused = 0>
__global__ void PointToPointKernel(FactorItems items, const float *p_observations,
                                   const float *q_observations) {
  int tid = threadIdx.x + blockIdx.x * blockDim.x;
  if (tid >= items.num_items) {
    return;
  }
  const int f = items.Factor(tid);
  dx::factor::PointToPointLinearize(items.state_pointers[tid], FactorPoint(p_observations, f),
                                    FactorPoint(q_observations, f), items.ItemResiduals(tid, 3),
                                    items.ItemJacobian(tid, 18));
}

/** One thread per item (PointToPlaneLinearize). */
template <int kUnused = 0>
__global__ void PointToPlaneKernel(FactorItems items, const float *p_observations,
                                   const float *q_observations, const float *nq_observations) {
  int tid = threadIdx.x + blockIdx.x * blockDim.x;
  if (tid >= items.num_items) {
    return;
  }
  const int f = items.Factor(tid);
  dx::factor::PointToPlaneLinearize(items.state_pointers[tid], FactorPoint(p_observations, f),
                                    FactorPoint(q_observations, f), FactorPoint(nq_observations, f),
                                    items.ItemResiduals(tid, 1), items.ItemJacobian(tid, 6));
}

/** One thread per item (SymmetricPointToPlaneLinearize). */
template <int kUnused = 0>
__global__ void SymmetricPointToPlaneKernel(FactorItems items, const float *p_observations,
                                            const float *q_observations,
                                            const float *np_observations,
                                            const float *nq_observations) {
  int tid = threadIdx.x + blockIdx.x * blockDim.x;
  if (tid >= items.num_items) {
    return;
  }
  const int f = items.Factor(tid);
  dx::factor::SymmetricPointToPlaneLinearize(
      items.state_pointers[tid], FactorPoint(p_observations, f), FactorPoint(q_observations, f),
      FactorPoint(np_observations, f), FactorPoint(nq_observations, f), items.ItemResiduals(tid, 1),
      items.ItemJacobian(tid, 6));
}

/** True when there is nothing to evaluate. */
inline bool Empty(const FactorItems &items) {
  return items.num_items <= 0 || items.num_factors <= 0;
}

/** Blocks of kBlock threads covering the items. */
inline unsigned Grid(const FactorItems &items) {
  return cunls::kernels::detail::GridSize(items.num_items, kBlock);
}

}  // namespace registration
}  // namespace detail

/** @brief Point-to-point (PointToPointLinearize): 3 residuals, 3 x 6 Jacobian per item. */
inline Status LinearizePointToPoint(const FactorItems &items, const float *p_observations,
                                    const float *q_observations, cudaStream_t stream) {
  using namespace detail::registration;
  if (Empty(items)) {
    return Status::kSuccess;
  }
  if (p_observations == nullptr || q_observations == nullptr) {
    return Status::kInvalidValue;
  }
  PointToPointKernel<><<<Grid(items), kBlock, 0, stream>>>(items, p_observations, q_observations);
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

/** @brief Point-to-plane (PointToPlaneLinearize): 1 residual, 1 x 6 Jacobian per item. */
inline Status LinearizePointToPlane(const FactorItems &items, const float *p_observations,
                                    const float *q_observations, const float *nq_observations,
                                    cudaStream_t stream) {
  using namespace detail::registration;
  if (Empty(items)) {
    return Status::kSuccess;
  }
  if (p_observations == nullptr || q_observations == nullptr || nq_observations == nullptr) {
    return Status::kInvalidValue;
  }
  PointToPlaneKernel<>
      <<<Grid(items), kBlock, 0, stream>>>(items, p_observations, q_observations, nq_observations);
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

/**
 * @brief Symmetric point-to-plane (SymmetricPointToPlaneLinearize): 1 residual, 1 x 6 Jacobian per
 * item.
 */
inline Status LinearizeSymmetricPointToPlane(const FactorItems &items, const float *p_observations,
                                             const float *q_observations,
                                             const float *np_observations,
                                             const float *nq_observations, cudaStream_t stream) {
  using namespace detail::registration;
  if (Empty(items)) {
    return Status::kSuccess;
  }
  if (p_observations == nullptr || q_observations == nullptr || np_observations == nullptr ||
      nq_observations == nullptr) {
    return Status::kInvalidValue;
  }
  SymmetricPointToPlaneKernel<><<<Grid(items), kBlock, 0, stream>>>(
      items, p_observations, q_observations, np_observations, nq_observations);
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

}  // namespace factor
}  // namespace kernels
}  // namespace cunls
