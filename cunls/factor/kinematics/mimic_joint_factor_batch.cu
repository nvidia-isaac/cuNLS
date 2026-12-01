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

// The mimic-joint factor: the linearization kernels are in
// cunls/factor/kinematics/kinematics_kernels.cuh, on cuNLSDx's device functions.

#include <stdexcept>

#include "cunls/common/helper.h"
#include "cunls/factor/kinematics/kinematics_kernels.cuh"
#include "cunls/factor/kinematics/mimic_joint_factor_batch.h"

namespace cunls {

MimicJointFactorBatch::MimicJointFactorBatch(const ArticulationTopology &topology,
                                             const int *mimic_dofs, const int *reference_dofs,
                                             const float *coefficients, size_t capacity)
    : ArticulationFactorBatch(topology, 1, capacity),
      mimic_dofs_(mimic_dofs),
      reference_dofs_(reference_dofs),
      coefficients_(coefficients) {
  if (mimic_dofs == nullptr || reference_dofs == nullptr || coefficients == nullptr) {
    throw std::invalid_argument(
        "MimicJointFactorBatch: mimic_dofs, reference_dofs and coefficients must be device "
        "arrays (got a null pointer). Fix: pass all three arrays.");
  }
}

bool MimicJointFactorBatch::Evaluate(float *residuals, float *jacobians,
                                     float const *const *state_pointers, cudaStream_t stream,
                                     const int *factor_ids, size_t num_factor_ids) const {
  const size_t num_factors = NumActiveFactors();
  const size_t n = num_factor_ids == 0 ? num_factors : num_factor_ids;
  if (n == 0 || num_factors == 0) return true;
  const cunlsdx::FactorItems items{static_cast<int>(n), static_cast<int>(num_factors),
                                   factor_ids,          state_pointers,
                                   residuals,           jacobians};
  THROW_ON_KERNEL_ERROR(cunls::kernels::factor::LinearizeMimicJoint(
      DxView(), items, mimic_dofs_, reference_dofs_, coefficients_, stream));
  return true;
}

}  // namespace cunls
