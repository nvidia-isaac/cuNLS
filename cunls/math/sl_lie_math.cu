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

// The batched Lie maps of sl_lie_math.h: compiled wrappers over cunls/math/lie_batch.cuh
// that throw on a CUDA error, for callers outside CUDA sources.

#include "cunls/common/helper.h"
#include "cunls/math/lie_batch.cuh"
#include "cunls/math/sl_lie_math.h"

namespace cunls {

void ComputeExpSL4(cudaStream_t stream, const float *twist, const size_t twist_stride,
                   const size_t transform_pitch, const size_t transform_stride, size_t size,
                   float *transform) {
  THROW_ON_KERNEL_ERROR(cunls::kernels::lie_batch::ComputeExpSL4(
      stream, twist, twist_stride, transform_pitch, transform_stride, size, transform));
}

void ComputeLogSL4(cudaStream_t stream, const float *transform, const size_t transform_pitch,
                   const size_t transform_stride, const size_t twist_stride, size_t size,
                   float *twist) {
  THROW_ON_KERNEL_ERROR(cunls::kernels::lie_batch::ComputeLogSL4(
      stream, transform, transform_pitch, transform_stride, twist_stride, size, twist));
}

void FillIdentity15x15(cudaStream_t stream, size_t size, float *matrices, const size_t pitch,
                       const size_t stride) {
  THROW_ON_KERNEL_ERROR(
      cunls::kernels::lie_batch::FillIdentity15x15(stream, size, matrices, pitch, stride));
}

}  // namespace cunls
