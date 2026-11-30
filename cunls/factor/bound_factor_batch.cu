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

// The vector-state constraint factors BoundFactorBatch and HalfspaceFactorBatch: the
// linearization kernels are in cunls/factor/bound_kernels.cuh, on cuNLSDx's device functions.

#include <cuda_runtime.h>

#include "cunls/common/helper.h"
#include "cunls/factor/bound_factor_batch.h"
#include "cunls/factor/bound_kernels.cuh"
#include "cunls/factor/halfspace_factor_batch.h"

namespace cunls {

void LaunchBoundConstraintKernel(const float *lower, const float *upper,
                                 float const *const *state_pointers, float *values,
                                 float *jacobians, int dim, size_t num_items, const int *factor_ids,
                                 size_t num_factors, cudaStream_t stream) {
  const cunlsdx::FactorItems items{static_cast<int>(num_items),
                                   static_cast<int>(num_factors),
                                   factor_ids,
                                   state_pointers,
                                   values,
                                   jacobians};
  THROW_ON_KERNEL_ERROR(cunls::kernels::factor::LinearizeBound(items, lower, upper, dim, stream));
}

void LaunchHalfspaceKernel(const float *normals, const float *offsets,
                           float const *const *state_pointers, float *residuals, float *jacobians,
                           int dim, size_t num_items, const int *factor_ids, size_t num_factors,
                           cudaStream_t stream) {
  const cunlsdx::FactorItems items{static_cast<int>(num_items),
                                   static_cast<int>(num_factors),
                                   factor_ids,
                                   state_pointers,
                                   residuals,
                                   jacobians};
  THROW_ON_KERNEL_ERROR(
      cunls::kernels::factor::LinearizeHalfspace(items, normals, offsets, dim, stream));
}

}  // namespace cunls
