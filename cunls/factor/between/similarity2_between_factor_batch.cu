/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 */

// The between factor: the linearization kernels are in cunls/factor/between/between_kernels.cuh, on
// cuNLSDx's device functions.

#include "cunls/common/helper.h"
#include "cunls/factor/between/between_kernels.cuh"
#include "cunls/factor/between/similarity2_between_factor_batch.h"

namespace cunls {

static_assert(sizeof(Similarity2Transform) == 9 * sizeof(float),
              "cuNLSDx reads each measurement as 9 contiguous floats");

Similarity2BetweenFactorBatch::Similarity2BetweenFactorBatch(
    const Similarity2Transform *pose_deltas_ptr, size_t capacity)
    : SizedFactorBatch(capacity), pose_deltas_ptr_(pose_deltas_ptr) {}

bool Similarity2BetweenFactorBatch::Evaluate(float *residuals, float *jacobians,
                                             float const *const *state_pointers,
                                             cudaStream_t stream, const int *factor_ids,
                                             size_t num_factor_ids) const {
  const size_t num_items = num_factor_ids == 0 ? NumActiveFactors() : num_factor_ids;
  if (num_items == 0 || NumActiveFactors() == 0) {
    return true;
  }
  const cunlsdx::FactorItems items{static_cast<int>(num_items),
                                   static_cast<int>(NumActiveFactors()),
                                   factor_ids,
                                   state_pointers,
                                   residuals,
                                   jacobians};
  THROW_ON_KERNEL_ERROR(cunls::kernels::factor::LinearizeSim2Between(
      items, reinterpret_cast<const float *>(pose_deltas_ptr_), stream));
  return true;
}

}  // namespace cunls
