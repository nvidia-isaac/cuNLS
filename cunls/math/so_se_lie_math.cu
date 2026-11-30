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

// The batched Lie maps of so_se_lie_math.h: compiled wrappers over cunls/math/lie_batch.cuh
// that throw on a CUDA error, for callers outside CUDA sources.

#include "cunls/common/helper.h"
#include "cunls/math/lie_batch.cuh"
#include "cunls/math/so_se_lie_math.h"

namespace cunls {

void ComputeLogSO2(cudaStream_t stream, const float *rotations, size_t rotation_stride,
                   size_t angle_stride, size_t size, float *angles) {
  THROW_ON_KERNEL_ERROR(cunls::kernels::lie_batch::ComputeLogSO2(stream, rotations, rotation_stride,
                                                                 angle_stride, size, angles));
}

void ComputeLogSE2(cudaStream_t stream, const float *transforms, size_t transform_stride,
                   size_t tangent_stride, size_t size, float *tangent) {
  THROW_ON_KERNEL_ERROR(cunls::kernels::lie_batch::ComputeLogSE2(
      stream, transforms, transform_stride, tangent_stride, size, tangent));
}

void ComputeJacobianRightInverseSE2(cudaStream_t stream, const float *tangent,
                                    size_t tangent_stride, size_t jacobian_stride, size_t size,
                                    float *jacobians) {
  THROW_ON_KERNEL_ERROR(cunls::kernels::lie_batch::ComputeJacobianRightInverseSE2(
      stream, tangent, tangent_stride, jacobian_stride, size, jacobians));
}

void ComputeLogSO3(cudaStream_t stream, const float *rotation, const size_t rotation_pitch,
                   const size_t rotation_stride, const size_t twist_stride, size_t size,
                   float *twist) {
  THROW_ON_KERNEL_ERROR(cunls::kernels::lie_batch::ComputeLogSO3(
      stream, rotation, rotation_pitch, rotation_stride, twist_stride, size, twist));
}

void ComputeJacobianRightInverseSO3(cudaStream_t stream, const float *twist,
                                    const size_t twist_stride, const size_t jacobian_inv_pitch,
                                    const size_t jacobian_inv_stride, size_t size,
                                    float *jacobian_inv) {
  THROW_ON_KERNEL_ERROR(cunls::kernels::lie_batch::ComputeJacobianRightInverseSO3(
      stream, twist, twist_stride, jacobian_inv_pitch, jacobian_inv_stride, size, jacobian_inv));
}

void ComputeExpSE3(cudaStream_t stream, const float *twist, const size_t twist_stride,
                   const size_t transform_pitch, const size_t transform_stride, size_t size,
                   float *transform) {
  THROW_ON_KERNEL_ERROR(cunls::kernels::lie_batch::ComputeExpSE3(
      stream, twist, twist_stride, transform_pitch, transform_stride, size, transform));
}

void ComputeLogSE3(cudaStream_t stream, const float *transform, const size_t transform_pitch,
                   const size_t transform_stride, const size_t twist_stride, size_t size,
                   float *twist) {
  THROW_ON_KERNEL_ERROR(cunls::kernels::lie_batch::ComputeLogSE3(
      stream, transform, transform_pitch, transform_stride, twist_stride, size, twist));
}

void ComputeJacobianLeftSE3(cudaStream_t stream, const float *twist, const size_t twist_stride,
                            const size_t jacobian_pitch, const size_t jacobian_stride, size_t size,
                            float *jacobian) {
  THROW_ON_KERNEL_ERROR(cunls::kernels::lie_batch::ComputeJacobianLeftSE3(
      stream, twist, twist_stride, jacobian_pitch, jacobian_stride, size, jacobian));
}

void ComputeJacobianRightInverseSE3(cudaStream_t stream, const float *twist,
                                    const size_t twist_stride, const size_t jacobian_pitch,
                                    const size_t jacobian_stride, size_t size, float *jacobian) {
  THROW_ON_KERNEL_ERROR(cunls::kernels::lie_batch::ComputeJacobianRightInverseSE3(
      stream, twist, twist_stride, jacobian_pitch, jacobian_stride, size, jacobian));
}

}  // namespace cunls
