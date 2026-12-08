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
 * sqrt information of the motion priors (cuNLSDx's cunlsdx/factor/motion.cuh). Every function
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
#include "cunls/factor/factor_items.h"
#include "cunlsdx/factor/motion.cuh"

namespace cunls {
namespace kernels {
namespace dx = ::cunlsdx;
namespace factor {

namespace information_detail {

constexpr int kBlockSize = 128;

// Vector layout of the weighting: vector v belongs to item v / vectors_per_item and starts at
// data[(v / vectors_per_item) * item_stride + (v % vectors_per_item)], element stride
// element_stride. Residuals: one vector per item, item stride m, element stride 1. Jacobians
// (m x J row-major per item): one vector per column, item stride m J, element stride J. Each
// vector is weighted y = S x in place with a fixed summation order, so an item gives bitwise the
// same result however many items are evaluated together.

/**
 * @brief The start of vector `vector_index` in `data` (see SqrtInformationVector).
 *
 * @param data [in] The residuals or Jacobians being weighted.
 * @param vector_index [in] The vector v, in [0, num_items vectors_per_item).
 * @param vectors_per_item [in] 1 for residuals; the Jacobian column count J for Jacobians.
 * @param item_stride [in] Floats between two items in `data`: m for residuals, m J for Jacobians.
 * @return data + (v / vectors_per_item) item_stride + (v % vectors_per_item).
 */
__device__ __forceinline__ float *SqrtInformationVector(float *data, int vector_index,
                                                        int vectors_per_item, int item_stride) {
  return data + static_cast<size_t>(vector_index / vectors_per_item) * item_stride +
         (vector_index % vectors_per_item);
}

/**
 * @brief Weights one vector in place, y = S x, with x staged in `staging`.
 *
 * One thread per vector. Copies x into `staging` first, so each entry of `data` is read once; fixed
 * summation order (bitwise reproducible).
 *
 * @param items [in] The batch: only its factor map is read (the factor of vector v is
 *        items.Factor(v / vectors_per_item)).
 * @param sqrt_information [in] residual_size² floats per factor: the row-major square-root
 *        information matrices S.
 * @param data [in,out] The residuals or Jacobians being weighted (see SqrtInformationVector).
 * @param residual_size [in] m: rows of S (the factor's residual size).
 * @param vectors_per_item [in] 1 for residuals; the Jacobian column count J for Jacobians.
 * @param item_stride [in] Floats between two items in `data`: m for residuals, m J for Jacobians.
 * @param element_stride [in] Floats between two elements of a vector: 1 for residuals, J for
 *        Jacobians.
 * @param vector_index [in] The vector v to weight, in [0, num_items vectors_per_item).
 * @param staging [in,out] Scratch for x: residual_size floats, staging_stride apart, owned by this
 *        thread (typically shared memory: staging = block_staging + threadIdx.x).
 * @param staging_stride [in] Floats between consecutive entries of `staging` (typically blockDim.x,
 *        so a warp's accesses are conflict-free).
 */
__device__ __forceinline__ void SqrtInformationStagedVector(const FactorItems &items,
                                                            const float *sqrt_information,
                                                            float *data, int residual_size,
                                                            int vectors_per_item, int item_stride,
                                                            int element_stride, int vector_index,
                                                            float *staging, int staging_stride) {
  const int m = items.Factor(vector_index / vectors_per_item);
  const float *S = sqrt_information + static_cast<size_t>(m) * residual_size * residual_size;
  float *x = SqrtInformationVector(data, vector_index, vectors_per_item, item_stride);

  for (int k = 0; k < residual_size; ++k) {
    staging[k * staging_stride] = x[k * element_stride];
  }
  for (int i = 0; i < residual_size; ++i) {
    float acc = 0.0f;
    for (int k = 0; k < residual_size; ++k) {
      acc += S[i * residual_size + k] * staging[k * staging_stride];
    }
    x[i * element_stride] = acc;
  }
}

/**
 * @brief Weights one vector in place, y = S x, without staging x.
 *
 * For residual sizes too large to stage: reads x and S from `data` and `sqrt_information`, writes y
 * = S x to `scratch`, then copies it back over x. One thread per vector; same summation order as
 * SqrtInformationStagedVector.
 *
 * @param items [in] The batch: only its factor map is read (the factor of vector v is
 *        items.Factor(v / vectors_per_item)).
 * @param sqrt_information [in] residual_size² floats per factor: the row-major square-root
 *        information matrices S.
 * @param data [in,out] The residuals or Jacobians being weighted (see SqrtInformationVector).
 * @param residual_size [in] m: rows of S (the factor's residual size).
 * @param vectors_per_item [in] 1 for residuals; the Jacobian column count J for Jacobians.
 * @param item_stride [in] Floats between two items in `data`: m for residuals, m J for Jacobians.
 * @param element_stride [in] Floats between two elements of a vector: 1 for residuals, J for
 *        Jacobians.
 * @param vector_index [in] The vector v to weight, in [0, num_items vectors_per_item).
 * @param scratch [out] residual_size floats owned by this thread (for example global memory):
 *        receives y before it is copied over x.
 */
__device__ __forceinline__ void SqrtInformationDirectVector(
    const FactorItems &items, const float *sqrt_information, float *data, int residual_size,
    int vectors_per_item, int item_stride, int element_stride, int vector_index, float *scratch) {
  const int m = items.Factor(vector_index / vectors_per_item);
  const float *S = sqrt_information + static_cast<size_t>(m) * residual_size * residual_size;
  float *x = SqrtInformationVector(data, vector_index, vectors_per_item, item_stride);
  for (int i = 0; i < residual_size; ++i) {
    float acc = 0.0f;
    for (int k = 0; k < residual_size; ++k) {
      acc += S[i * residual_size + k] * x[k * element_stride];
    }
    scratch[i] = acc;
  }
  for (int i = 0; i < residual_size; ++i) {
    x[i * element_stride] = scratch[i];
  }
}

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
  if (f >= (int)num_factors) {
    return;
  }
  dx::factor::ConstantVelocitySqrtInformation<Dim>(
      dt[f], qc_diag, sqrt_information_out + static_cast<size_t>(f) * 4 * Dim * Dim);
}

template <int Dim>
__global__ void ConstantAccelerationSqrtInformationKernel(const float *dt, const float *qc_diag,
                                                          size_t num_factors,
                                                          float *sqrt_information_out) {
  const int f = threadIdx.x + blockIdx.x * blockDim.x;
  if (f >= (int)num_factors) {
    return;
  }
  dx::factor::ConstantAccelerationSqrtInformation<Dim>(
      dt[f], qc_diag, sqrt_information_out + static_cast<size_t>(f) * 9 * Dim * Dim);
}

constexpr size_t kMotionBlockSize = 256;

/** y = S x for the vectors_per_item vectors of each item (layout: see the vector layout above). */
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
  if (num_items <= 0 || residual_size <= kSqrtInformationMaxStaged) {
    return 0;
  }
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
  if (num_factors == 0) {
    return Status::kSuccess;
  }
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
  if (num_factors == 0) {
    return Status::kSuccess;
  }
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
  if (sqrt_information == nullptr || data == nullptr) {
    return Status::kInvalidValue;
  }
  const size_t num_vectors = static_cast<size_t>(items.num_items) * vectors_per_item;
  const unsigned num_blocks = cunls::kernels::detail::GridSize(num_vectors, kBlockSize);
  if (residual_size <= kSqrtInformationMaxStaged) {
    const size_t shared_bytes = kBlockSize * residual_size * sizeof(float);
    SqrtInformationStagedKernel<><<<num_blocks, kBlockSize, shared_bytes, stream>>>(
        items, sqrt_information, data, residual_size, vectors_per_item, item_stride, element_stride,
        static_cast<int>(num_vectors));
    return cunls::kernels::detail::Check(cudaPeekAtLastError());
  }
  if (scratch == nullptr) {
    return Status::kInvalidValue;
  }
  SqrtInformationDirectKernel<><<<num_blocks, kBlockSize, 0, stream>>>(
      items, sqrt_information, data, residual_size, vectors_per_item, item_stride, element_stride,
      static_cast<int>(num_vectors), scratch);
  return cunls::kernels::detail::Check(cudaPeekAtLastError());
}

}  // namespace information_detail

}  // namespace factor
}  // namespace kernels
}  // namespace cunls
