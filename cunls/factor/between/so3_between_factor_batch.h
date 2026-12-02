/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved. SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include <cuda_runtime.h>

#include "cunls/common/device_vector.h"
#include "cunls/common/types.h"
#include "cunls/factor/sized_factor_batch.h"

namespace cunls {

/**
 * @brief Batch factor for SO(3) between constraints.
 *
 * residual = Log( Delta * R_left^T * R_right )  (3-vector), the convention of every
 * between factor (the rotation part of the SE(3) between): zero at
 * R_left = R_right * Delta, i.e. Delta = R_right^T * R_left.
 *
 * Left Jacobian: -J_l^{-1}(r) * Ad(Delta), with SO(3) adjoint Ad(R) = R. Right
 * Jacobian: J_r^{-1}(r). These follow from SO3StateBatch::Plus applying a
 * right-multiplicative local update (X' = X * Exp(eps)).
 */
class SO3BetweenFactorBatch : public SizedFactorBatch<3, 3, 3> {
  using Base = SizedFactorBatch<3, 3, 3>;

 public:
  SO3BetweenFactorBatch(const SO3Rotation *pose_deltas_ptr, size_t capacity);

  /** @brief Evaluates residuals and Jacobians; follows FactorBatch::Evaluate's item contract. */
  bool Evaluate(float *residuals, float *jacobians, float const *const *state_pointers,
                cudaStream_t stream, const int *factor_ids = nullptr,
                size_t num_factor_ids = 0) const override;

 private:
  const Matrix<3> *pose_deltas_ptr_;
};

}  // namespace cunls
