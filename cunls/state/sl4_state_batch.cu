/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 */

#include "cunls/common/helper.h"
#include "cunls/state/sl4_state_batch.h"
#include "cunls/state/state_kernels.cuh"

namespace cunls {

SL4StateBatch::SL4StateBatch(const float *device_ptr, size_t capacity)
    : Base(device_ptr, capacity), delta_transforms_(capacity), twists_(capacity * 15) {}

SL4StateBatch::SL4StateBatch(const float *device_ptr, size_t capacity,
                             const int *device_constant_state_ids, size_t const_capacity)
    : Base(device_ptr, capacity, device_constant_state_ids, const_capacity),
      delta_transforms_(capacity),
      twists_(capacity * 15) {}

void SL4StateBatch::Plus(const float *x, const float *delta, float *x_plus_delta,
                         cudaStream_t stream, size_t num_replicas) {
  const int n = static_cast<int>(NumActiveStates() * num_replicas);
  if (n == 0) {
    return;
  }
  // Scratch is sized for all replicas; resize keeps capacity, so it grows once.
  twists_.resize(static_cast<size_t>(n) * 15);
  delta_transforms_.resize(static_cast<size_t>(n));

  THROW_ON_KERNEL_ERROR(cunls::kernels::state::PlusSL4(
      x, delta, x_plus_delta, static_cast<size_t>(n), reinterpret_cast<float *>(twists_.data()),
      reinterpret_cast<float *>(delta_transforms_.data()), stream));
}

}  // namespace cunls
