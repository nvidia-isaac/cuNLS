/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 */

// The vector between factor: the linearization kernels are in
// cunls/factor/between/between_kernels.cuh, on cuNLSDx's device functions.

#include "cunls/common/helper.h"
#include "cunls/factor/between/between_kernels.cuh"
#include "cunls/factor/between/vector_between_factor_batch.h"

namespace cunls {

void LaunchVectorBetweenFactorKernel(const float *deltas, float const *const *state_pointers,
                                     float *residuals, float *jacobians, int dim, int num_items,
                                     const int *factor_ids, int num_factors, cudaStream_t stream) {
  const cunlsdx::FactorItems items{num_items,      num_factors, factor_ids,
                                   state_pointers, residuals,   jacobians};
  THROW_ON_KERNEL_ERROR(cunls::kernels::factor::LinearizeVectorBetween(items, deltas, dim, stream));
}

}  // namespace cunls
