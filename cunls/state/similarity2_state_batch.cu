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

#include "cunls/common/helper.h"
#include "cunls/state/similarity2_state_batch.h"
#include "cunls/state/state_kernels.cuh"

namespace cunls {

Similarity2StateBatch::Similarity2StateBatch(const float *device_ptr, size_t capacity)
    : Base(device_ptr, capacity) {}

Similarity2StateBatch::Similarity2StateBatch(const float *device_ptr, size_t capacity,
                                             const int *device_constant_state_ids,
                                             size_t const_capacity)
    : Base(device_ptr, capacity, device_constant_state_ids, const_capacity) {}

void Similarity2StateBatch::Plus(const float *x, const float *delta, float *x_plus_delta,
                                 cudaStream_t stream, size_t num_replicas) {
  const size_t num_transforms = NumActiveStates() * num_replicas;
  if (num_transforms == 0) {
    return;
  }
  const int n = static_cast<int>(num_transforms);
  THROW_ON_KERNEL_ERROR(cunls::kernels::state::PlusSim2(x, delta, x_plus_delta, n, stream));
}

}  // namespace cunls
