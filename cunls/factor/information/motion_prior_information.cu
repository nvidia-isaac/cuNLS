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

// The closed-form sqrt information of the motion priors: the kernels are in
// cunls/factor/information/information_kernels.cuh.

#include "cunls/common/helper.h"
#include "cunls/factor/information/information_kernels.cuh"
#include "cunls/factor/information/motion_prior_information.h"

namespace cunls {

template <int Dim>
void ComputeConstantVelocitySqrtInformation(cudaStream_t stream, const float *dt_ptr,
                                            const float *qc_diag_ptr, size_t num_factors,
                                            float *sqrt_information_out) {
  THROW_ON_KERNEL_ERROR(cunls::kernels::factor::ComputeConstantVelocitySqrtInformation<Dim>(
      dt_ptr, qc_diag_ptr, num_factors, sqrt_information_out, stream));
}

template <int Dim>
void ComputeConstantAccelerationSqrtInformation(cudaStream_t stream, const float *dt_ptr,
                                                const float *qc_diag_ptr, size_t num_factors,
                                                float *sqrt_information_out) {
  THROW_ON_KERNEL_ERROR(cunls::kernels::factor::ComputeConstantAccelerationSqrtInformation<Dim>(
      dt_ptr, qc_diag_ptr, num_factors, sqrt_information_out, stream));
}

// Explicit instantiations for the four supported pose tangent dimensions:
// SE(3)=6, SE(2)/SO(3)=3, SO(2)=1.
template void ComputeConstantVelocitySqrtInformation<6>(cudaStream_t, const float *, const float *,
                                                        size_t, float *);
template void ComputeConstantVelocitySqrtInformation<3>(cudaStream_t, const float *, const float *,
                                                        size_t, float *);
template void ComputeConstantVelocitySqrtInformation<1>(cudaStream_t, const float *, const float *,
                                                        size_t, float *);

template void ComputeConstantAccelerationSqrtInformation<6>(cudaStream_t, const float *,
                                                            const float *, size_t, float *);
template void ComputeConstantAccelerationSqrtInformation<3>(cudaStream_t, const float *,
                                                            const float *, size_t, float *);
template void ComputeConstantAccelerationSqrtInformation<1>(cudaStream_t, const float *,
                                                            const float *, size_t, float *);

}  // namespace cunls
