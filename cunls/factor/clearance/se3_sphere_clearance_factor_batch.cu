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

// The clearance factor: the linearization kernels are in
// cunls/factor/clearance/clearance_kernels.cuh, on cuNLSDx's device functions.

#include <stdexcept>

#include "cunls/common/helper.h"
#include "cunls/factor/clearance/clearance_kernels.cuh"
#include "cunls/factor/clearance/se3_sphere_clearance_factor_batch.h"

namespace cunls {

SE3SphereClearanceFactorBatch::SE3SphereClearanceFactorBatch(const float *obstacles, float margin,
                                                             size_t capacity)
    : SizedFactorBatch(capacity), obstacles_(obstacles), margin_(margin) {
  if (obstacles_ == nullptr) {
    throw std::invalid_argument("SE3SphereClearanceFactorBatch: obstacles must not be null");
  }
}

bool SE3SphereClearanceFactorBatch::Evaluate(float *residuals, float *jacobians,
                                             float const *const *state_pointers,
                                             cudaStream_t stream, const int *factor_ids,
                                             size_t num_factor_ids) const {
  const size_t num_factors = NumActiveFactors();
  const size_t num_items = num_factor_ids == 0 ? num_factors : num_factor_ids;
  if (num_items == 0 || num_factors == 0) return true;
  const cunlsdx::FactorItems items{static_cast<int>(num_items),
                                   static_cast<int>(num_factors),
                                   factor_ids,
                                   state_pointers,
                                   residuals,
                                   jacobians};
  THROW_ON_KERNEL_ERROR(
      cunls::kernels::factor::LinearizeSE3SphereClearance(items, obstacles_, margin_, stream));
  return true;
}

}  // namespace cunls
