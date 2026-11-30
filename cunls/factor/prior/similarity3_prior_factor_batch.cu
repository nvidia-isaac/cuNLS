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

// The prior factor: the linearization kernels are in cunls/factor/prior/prior_kernels.cuh, on
// cuNLSDx's device functions.

#include "cunls/common/helper.h"
#include "cunls/factor/prior/prior_kernels.cuh"
#include "cunls/factor/prior/similarity3_prior_factor_batch.h"

namespace cunls {

Similarity3PriorFactorBatch::Similarity3PriorFactorBatch(
    const Similarity3Transform *observations_ptr, size_t capacity)
    : SizedFactorBatch(capacity), observations_ptr_(observations_ptr) {}

bool Similarity3PriorFactorBatch::Evaluate(float *residuals, float *jacobians,
                                           float const *const *state_pointers, cudaStream_t stream,
                                           const int *factor_ids, size_t num_factor_ids) const {
  const size_t num_items = num_factor_ids == 0 ? NumActiveFactors() : num_factor_ids;
  if (num_items == 0 || NumActiveFactors() == 0) {
    return true;
  }
  const cunlsdx::FactorItems items{static_cast<int>(num_items),
                                   static_cast<int>(NumActiveFactors()),
                                   factor_ids,
                                   state_pointers,
                                   residuals,
                                   jacobians};
  THROW_ON_KERNEL_ERROR(cunls::kernels::factor::LinearizeSim3Prior(
      items, reinterpret_cast<const float *>(observations_ptr_), stream));
  return true;
}

}  // namespace cunls
