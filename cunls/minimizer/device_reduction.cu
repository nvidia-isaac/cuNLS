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

// Device reductions: compiled wrappers over cuNLSDx (cunls/minimizer/reduce_kernels.cuh) that throw
// on error.

#include "cunls/common/helper.h"
#include "cunls/minimizer/device_reduction.h"
#include "cunls/minimizer/reduce_kernels.cuh"

namespace cunls {

size_t ReducePartialCount(size_t n) { return cunls::kernels::reduce::PartialCount(n); }

void ReduceSumToDevice(cudaStream_t stream, const float *input, size_t n, float *d_output,
                       float *d_partials) {
  THROW_ON_KERNEL_ERROR(cunls::kernels::reduce::Sum(input, n, d_output, d_partials, stream));
}

void DotProductToDevice(cudaStream_t stream, const float *a, const float *b, size_t n,
                        float *d_output, float *d_partials) {
  THROW_ON_KERNEL_ERROR(cunls::kernels::reduce::Dot(a, b, n, d_output, d_partials, stream));
}

void WeightedDotProductToDevice(cudaStream_t stream, const float *a, const float *w, const float *b,
                                size_t n, float *d_output, float *d_partials) {
  THROW_ON_KERNEL_ERROR(
      cunls::kernels::reduce::WeightedDot(a, w, b, n, d_output, d_partials, stream));
}

}  // namespace cunls
