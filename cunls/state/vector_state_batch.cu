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

#include <cuda_runtime.h>

#include "cunls/common/helper.h"
#include "cunls/state/state_kernels.cuh"
#include "cunls/state/vector_state_batch.h"

namespace cunls {

/** @copydoc CalculateVectorPlus */
void CalculateVectorPlus(const float *x, const float *delta, float *x_plus_delta, size_t num_params,
                         int dim, cudaStream_t stream, const float *lower, const float *upper,
                         size_t bound_values) {
  THROW_ON_KERNEL_ERROR(cunls::kernels::state::PlusVector(x, delta, x_plus_delta, num_params, dim,
                                                          stream, lower, upper, bound_values));
}

}  // namespace cunls
