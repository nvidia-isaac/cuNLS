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
 * @file information_factor_batch_kernels.cu
 * @brief Per-item sqrt-information weighting used by InformationFactorBatch: the kernels are in
 * cunls/factor/information/information_kernels.cuh. Each item is multiplied by the sqrt-information
 * matrix of its factor with a fixed per-item summation order, so an item gives bitwise the same
 * result however many items are evaluated together.
 */

#include <cuda_runtime.h>

#include <numeric>

#include "cunls/common/helper.h"
#include "cunls/factor/information/information_factor_batch.h"
#include "cunls/factor/information/information_kernels.cuh"

namespace cunls {

namespace {

/**
 * Weights the residuals (jacobian_cols == 0) or the Jacobians of num_items items. Residual sizes
 * too large for shared-memory staging take stream-ordered scratch, freed once the kernel has
 * run, without a host sync.
 */
void LaunchSqrtInformation(const float *sqrt_information, float *residuals, float *jacobians,
                           size_t residual_size, size_t jacobian_cols, size_t num_items,
                           const int *factor_ids, size_t num_factors, cudaStream_t stream) {
  if (num_items == 0 || residual_size == 0) {
    return;
  }
  if (num_factors == 0) {
    num_factors = num_items;
  }
  const cunlsdx::FactorItems items{static_cast<int>(num_items),
                                   static_cast<int>(num_factors),
                                   factor_ids,
                                   nullptr,
                                   residuals,
                                   jacobians};
  const int m = static_cast<int>(residual_size);
  const int cols = static_cast<int>(jacobian_cols);
  const size_t scratch_floats = cunls::kernels::factor::SqrtInformationScratchFloats(
      items.num_items, m, jacobians != nullptr ? cols : 1);
  float *scratch = nullptr;
  if (scratch_floats > 0) {
    THROW_ON_CUDA_ERROR(cudaMallocAsync(&scratch, scratch_floats * sizeof(float), stream));
  }
  const cunls::kernels::Status status =
      jacobians != nullptr ? cunls::kernels::factor::ApplySqrtInformationToJacobians(
                                 items, sqrt_information, m, cols, scratch, stream)
                           : cunls::kernels::factor::ApplySqrtInformationToResiduals(
                                 items, sqrt_information, m, scratch, stream);
  if (scratch != nullptr) {
    THROW_ON_CUDA_ERROR(cudaFreeAsync(scratch, stream));
  }
  THROW_ON_KERNEL_ERROR(status);
}

}  // namespace

void ApplyInformationToResidualItems(const float *sqrt_information, float *residuals,
                                     size_t residual_size, size_t num_items, const int *factor_ids,
                                     size_t num_factors, cudaStream_t stream) {
  LaunchSqrtInformation(sqrt_information, residuals, nullptr, residual_size, 0, num_items,
                        factor_ids, num_factors, stream);
}

void ApplyInformationToJacobianItems(const float *sqrt_information, float *jacobians,
                                     size_t residual_size, size_t jacobian_pitch, size_t num_items,
                                     const int *factor_ids, size_t num_factors,
                                     cudaStream_t stream) {
  if (jacobian_pitch == 0) {
    return;
  }
  LaunchSqrtInformation(sqrt_information, nullptr, jacobians, residual_size, jacobian_pitch,
                        num_items, factor_ids, num_factors, stream);
}

bool EvaluateWithSqrtInformation(const FactorBatch &inner, const float *sqrt_information,
                                 float *residuals, float *jacobians,
                                 float const *const *state_pointers, cudaStream_t stream,
                                 const int *factor_ids, size_t num_factor_ids) {
  const size_t num_factors = inner.NumActiveFactors();
  const size_t num_items = num_factor_ids == 0 ? num_factors : num_factor_ids;
  if (num_items == 0 || num_factors == 0) return true;
  if (!inner.Evaluate(residuals, jacobians, state_pointers, stream, factor_ids, num_items)) {
    return false;
  }
  const size_t rsize = inner.ResidualsSize();
  if (residuals != nullptr) {
    ApplyInformationToResidualItems(sqrt_information, residuals, rsize, num_items, factor_ids,
                                    num_factors, stream);
  }
  if (jacobians != nullptr) {
    const auto sizes = inner.StateSizes();
    const size_t pitch = std::accumulate(sizes.begin(), sizes.end(), size_t{0});
    ApplyInformationToJacobianItems(sqrt_information, jacobians, rsize, pitch, num_items,
                                    factor_ids, num_factors, stream);
  }
  return true;
}

}  // namespace cunls
