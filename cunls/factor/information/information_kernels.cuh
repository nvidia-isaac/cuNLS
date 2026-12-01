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
 * @file information_kernels.cuh
 * @brief Weighting by square-root information matrices, and the closed-form
 * sqrt information of the motion priors (cunlsdx/factor/information.cuh). Every function
 * runs on `stream` without host synchronization and returns a Status.
 *
 * `sqrt_information` holds the N row-major m x m matrices S_f (m = residual size); item t is
 * weighted by S_f(t), f(t) = items.Factor(t): r_t := S r_t and J_t := S J_t, in place. Residual
 * sizes up to kSqrtInformationMaxStaged are staged in shared memory and need no scratch;
 * larger ones need SqrtInformationScratchFloats() floats of `scratch`.
 */

#pragma once

#include <cuda_runtime.h>

#include <cstddef>

#include "cunls/common/kernel_status.h"
#include "cunlsdx/core/items.h"
#include "cunlsdx/factor/information.cuh"

namespace cunls {
namespace kernels {
using namespace ::cunlsdx;
namespace factor {
using namespace ::cunlsdx::factor;

namespace information_detail {

constexpr int kBlockSize = 128;

template <int kUnused = 0>
__global__ void SqrtInformationStagedKernel(FactorItems items, const float *sqrt_information,
                                            float *data, int residual_size, int vectors_per_item,
                                            int item_stride, int element_stride, int num_vectors) {
  extern __shared__ float staging[];
  const int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= num_vectors) {
    return;
  }
  SqrtInformationStagedVector(items, sqrt_information, data, residual_size, vectors_per_item,
                              item_stride, element_stride, v, staging + threadIdx.x, blockDim.x);
}

template <int kUnused = 0>
__global__ void SqrtInformationDirectKernel(FactorItems items, const float *sqrt_information,
                                            float *data, int residual_size, int vectors_per_item,
                                            int item_stride, int element_stride, int num_vectors,
                                            float *scratch) {
  const int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= num_vectors) {
    return;
  }
  SqrtInformationDirectVector(items, sqrt_information, data, residual_size, vectors_per_item,
                              item_stride, element_stride, v,
                              scratch + static_cast<size_t>(v) * residual_size);
}

template <int Dim>
__global__ void ConstantVelocitySqrtInformationKernel(const float *dt, const float *qc_diag,
                                                      size_t num_factors,
                                                      float *sqrt_information_out) {
  const int f = threadIdx.x + blockIdx.x * blockDim.x;
  if (f >= (int)num_factors) return;
  ConstantVelocitySqrtInformationItem<Dim>(dt, qc_diag, f, sqrt_information_out);
}

template <int Dim>
__global__ void ConstantAccelerationSqrtInformationKernel(const float *dt, const float *qc_diag,
                                                          size_t num_factors,
                                                          float *sqrt_information_out) {
  const int f = threadIdx.x + blockIdx.x * blockDim.x;
  if (f >= (int)num_factors) return;
  ConstantAccelerationSqrtInformationItem<Dim>(dt, qc_diag, f, sqrt_information_out);
}

constexpr size_t kMotionBlockSize = 256;

/** y = S x for the vectors_per_item vectors of each item (layout: device information.cuh). */
inline Status ApplySqrtInformation(const FactorItems &items, const float *sqrt_information,
                                   float *data, int residual_size, int vectors_per_item,
                                   int item_stride, int element_stride, float *scratch,
                                   cudaStream_t stream);

}  // namespace information_detail

/// Largest residual size staged in shared memory (48 KiB per block of 128 threads); larger
/// sizes read global memory directly and need scratch.
constexpr int kSqrtInformationMaxStaged =
    48 * 1024 / (information_detail::kBlockSize * static_cast<int>(sizeof(float)));

/**
 * @brief Floats of scratch that weighting @p num_items items of residual size @p residual_size
 * needs, per vector of @p vectors_per_item per item (1 for residuals, the Jacobian columns J for
 * Jacobians): 0 up to kSqrtInformationMaxStaged, else num_items * vectors_per_item *
 * residual_size.
 */
inline size_t SqrtInformationScratchFloats(int num_items, int residual_size, int vectors_per_item) {
  if (num_items <= 0 || residual_size <= kSqrtInformationMaxStaged) return 0;
  return static_cast<size_t>(num_items) * vectors_per_item * residual_size;
}

/**
 * @brief r_t := S_f(t) r_t for the residuals of `items` (items.residuals, m floats per item).
 * @p scratch: SqrtInformationScratchFloats(n, m, 1) floats (may be null if that is 0).
 */
inline Status ApplySqrtInformationToResiduals(const FactorItems &items,
                                              const float *sqrt_information, int residual_size,
                                              float *scratch, cudaStream_t stream) {
  return information_detail::ApplySqrtInformation(items, sqrt_information, items.residuals,
                                                  residual_size, 1, residual_size, 1, scratch,
                                                  stream);
}

/**
 * @brief J_t := S_f(t) J_t for the Jacobians of `items` (items.jacobians, row-major m x
 * @p jacobian_cols per item). @p scratch: SqrtInformationScratchFloats(n, m, jacobian_cols)
 * floats (may be null if that is 0).
 */
inline Status ApplySqrtInformationToJacobians(const FactorItems &items,
                                              const float *sqrt_information, int residual_size,
                                              int jacobian_cols, float *scratch,
                                              cudaStream_t stream) {
  return information_detail::ApplySqrtInformation(
      items, sqrt_information, items.jacobians, residual_size, jacobian_cols,
      residual_size * jacobian_cols, jacobian_cols, scratch, stream);
}

/**
 * @brief Sqrt information of @p num_factors constant-velocity motion priors of tangent size Dim:
 * row-major (2 Dim) x (2 Dim) per factor into @p sqrt_information_out, from the time steps
 * @p dt (one per factor) and the process-noise PSD diagonal @p qc_diag (Dim floats).
 */
template <int Dim>
inline Status ComputeConstantVelocitySqrtInformation(const float *dt, const float *qc_diag,
                                                     size_t num_factors,
                                                     float *sqrt_information_out,
                                                     cudaStream_t stream) {
  if (num_factors == 0) return Status::kSuccess;
  const unsigned blocks =
      cunls::kernels::detail::GridSize(num_factors, information_detail::kMotionBlockSize);
  information_detail::ConstantVelocitySqrtInformationKernel<Dim>
      <<<blocks, information_detail::kMotionBlockSize, 0, stream>>>(dt, qc_diag, num_factors,
                                                                    sqrt_information_out);
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

/**
 * @brief Sqrt information of @p num_factors constant-acceleration motion priors of tangent size
 * Dim: row-major (3 Dim) x (3 Dim) per factor (see ComputeConstantVelocitySqrtInformation).
 */
template <int Dim>
inline Status ComputeConstantAccelerationSqrtInformation(const float *dt, const float *qc_diag,
                                                         size_t num_factors,
                                                         float *sqrt_information_out,
                                                         cudaStream_t stream) {
  if (num_factors == 0) return Status::kSuccess;
  const unsigned blocks =
      cunls::kernels::detail::GridSize(num_factors, information_detail::kMotionBlockSize);
  information_detail::ConstantAccelerationSqrtInformationKernel<Dim>
      <<<blocks, information_detail::kMotionBlockSize, 0, stream>>>(dt, qc_diag, num_factors,
                                                                    sqrt_information_out);
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

namespace information_detail {

inline Status ApplySqrtInformation(const FactorItems &items, const float *sqrt_information,
                                   float *data, int residual_size, int vectors_per_item,
                                   int item_stride, int element_stride, float *scratch,
                                   cudaStream_t stream) {
  if (items.num_items <= 0 || items.num_factors <= 0 || residual_size <= 0 ||
      vectors_per_item <= 0) {
    return Status::kSuccess;
  }
  if (sqrt_information == nullptr || data == nullptr) return Status::kInvalidValue;
  const size_t num_vectors = static_cast<size_t>(items.num_items) * vectors_per_item;
  const unsigned num_blocks = cunls::kernels::detail::GridSize(num_vectors, kBlockSize);
  if (residual_size <= kSqrtInformationMaxStaged) {
    const size_t shared_bytes = kBlockSize * residual_size * sizeof(float);
    SqrtInformationStagedKernel<><<<num_blocks, kBlockSize, shared_bytes, stream>>>(
        items, sqrt_information, data, residual_size, vectors_per_item, item_stride, element_stride,
        static_cast<int>(num_vectors));
    return cunls::kernels::detail::Check(cudaPeekAtLastError());
  }
  if (scratch == nullptr) return Status::kInvalidValue;
  SqrtInformationDirectKernel<><<<num_blocks, kBlockSize, 0, stream>>>(
      items, sqrt_information, data, residual_size, vectors_per_item, item_stride, element_stride,
      static_cast<int>(num_vectors), scratch);
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

}  // namespace information_detail

}  // namespace factor
}  // namespace kernels
}  // namespace cunls
