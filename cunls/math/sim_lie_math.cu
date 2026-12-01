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

// The batched Lie maps of sim_lie_math.h: compiled wrappers over cunls/math/lie_batch.cuh
// that throw on a CUDA error, for callers outside CUDA sources.

#include "cunls/common/helper.h"
#include "cunls/math/lie_batch.cuh"
#include "cunls/math/sim_lie_math.h"

namespace cunls {

void ComputeLogSim2(cudaStream_t stream, const float *transforms, size_t transform_stride,
                    size_t tangent_stride, size_t size, float *tangent) {
  THROW_ON_KERNEL_ERROR(cunls::kernels::lie_batch::ComputeLogSim2(
      stream, transforms, transform_stride, tangent_stride, size, tangent));
}

void ComputeJacobianRightInverseSim2(cudaStream_t stream, const float *tangent,
                                     size_t tangent_stride, size_t jacobian_stride, size_t size,
                                     float *jacobians) {
  THROW_ON_KERNEL_ERROR(cunls::kernels::lie_batch::ComputeJacobianRightInverseSim2(
      stream, tangent, tangent_stride, jacobian_stride, size, jacobians));
}

void ComputeLogSim3(cudaStream_t stream, const float *transforms, size_t transform_stride,
                    size_t tangent_stride, size_t size, float *tangent) {
  THROW_ON_KERNEL_ERROR(cunls::kernels::lie_batch::ComputeLogSim3(
      stream, transforms, transform_stride, tangent_stride, size, tangent));
}

void ComputeJacobianRightInverseSim3(cudaStream_t stream, const float *tangent,
                                     size_t tangent_stride, size_t jacobian_stride, size_t size,
                                     float *jacobians) {
  THROW_ON_KERNEL_ERROR(cunls::kernels::lie_batch::ComputeJacobianRightInverseSim3(
      stream, tangent, tangent_stride, jacobian_stride, size, jacobians));
}

}  // namespace cunls
