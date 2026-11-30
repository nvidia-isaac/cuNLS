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

// The vector prior: the linearization kernels are in cunls/factor/prior/prior_kernels.cuh, on
// cuNLSDx's device functions.

#include "cunls/common/helper.h"
#include "cunls/factor/prior/prior_kernels.cuh"
#include "cunls/factor/prior/prior_vector_factor_batch.h"

namespace cunls {

void LaunchPriorVectorFactorKernel(const float *observations, float const *const *state_pointers,
                                   float *residuals, float *jacobians, int dim, int num_vectors,
                                   cudaStream_t stream, const int *factor_ids, int num_factors) {
  if (num_factors == 0) {
    num_factors = num_vectors;
  }
  const cunlsdx::FactorItems items{num_vectors,    num_factors, factor_ids,
                                   state_pointers, residuals,   jacobians};
  THROW_ON_KERNEL_ERROR(
      cunls::kernels::factor::LinearizeVectorPrior(items, observations, dim, stream));
}

}  // namespace cunls
