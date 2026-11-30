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

// The weighted wrapper: the weighting kernels are in cunls/factor/wrapper_kernels.cuh, on cuNLSDx's
// device functions.

#include <cuda_runtime.h>

#include <numeric>

#include "cunls/common/helper.h"
#include "cunls/factor/weighted_factor_batch.h"
#include "cunls/factor/wrapper_kernels.cuh"

namespace cunls {

bool EvaluateWeighted(const FactorBatch &inner, float uniform_weight,
                      const float *per_factor_weights, float *residuals, float *jacobians,
                      float const *const *state_pointers, cudaStream_t stream,
                      const int *factor_ids, size_t num_factor_ids) {
  const size_t num_factors = inner.NumActiveFactors();
  const size_t num_items = num_factor_ids == 0 ? num_factors : num_factor_ids;
  if (num_items == 0 || num_factors == 0) return true;
  if (!inner.Evaluate(residuals, jacobians, state_pointers, stream, factor_ids, num_items)) {
    return false;
  }
  size_t pitch = 0;
  if (jacobians != nullptr) {
    const auto sizes = inner.StateSizes();
    pitch = std::accumulate(sizes.begin(), sizes.end(), size_t{0});
  }
  const cunlsdx::FactorItems items{static_cast<int>(num_items),
                                   static_cast<int>(num_factors),
                                   factor_ids,
                                   state_pointers,
                                   residuals,
                                   jacobians};
  THROW_ON_KERNEL_ERROR(cunls::kernels::factor::WeightFactorItems(
      items, inner.ResidualsSize(), pitch, uniform_weight, per_factor_weights, stream));
  return true;
}

}  // namespace cunls
