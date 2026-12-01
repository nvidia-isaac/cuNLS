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

// The between factor: the linearization kernels are in cunls/factor/between/between_kernels.cuh, on
// cuNLSDx's device functions.

#include "cunls/common/helper.h"
#include "cunls/factor/between/between_kernels.cuh"
#include "cunls/factor/between/se3_between_factor_batch.h"

namespace cunls {

static_assert(sizeof(SE3Transform) == 16 * sizeof(float),
              "cuNLSDx reads each measurement as 16 contiguous floats");

SE3BetweenFactorBatch::SE3BetweenFactorBatch(const SE3Transform *pose_deltas_ptr, size_t capacity)
    : SizedFactorBatch(capacity), pose_deltas_ptr_(pose_deltas_ptr) {}

bool SE3BetweenFactorBatch::Evaluate(float *residuals, float *jacobians,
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
  THROW_ON_KERNEL_ERROR(cunls::kernels::factor::LinearizeSE3Between(
      items, reinterpret_cast<const float *>(pose_deltas_ptr_), stream));
  return true;
}

}  // namespace cunls
