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

#pragma once

#include <cuda/std/array>

#include "cunls/common/helper.h"
#include "cunls/common/types.h"
#include "cunls/factor/sized_factor_batch.h"

namespace cunls {

/**
 * @brief Factor batch for symmetric point-to-plane constraints.
 *
 * Computes the scalar residual that symmetrically measures the signed distance
 * between a target point p moved by T^{-1} and a source point q moved by T,
 * projected onto the sum of their normals:
 *   residual = (T^{-1} @ p - T @ q) . (Np + Nq)
 *            = (R^T*(p - t) - (R*q + t))^T * (Np + Nq)
 *
 * where R is the 3x3 rotation matrix and t is the translation vector of T. T is
 * the half transform: the residual is zero at p = T^2 q, so T^2 maps the source
 * frame to the target frame, the same direction as the point-to-point and
 * point-to-plane factors (zero at p = T q). Use T^2 as the registration result.
 *
 * The factor has:
 * - 1 residual (scalar symmetric signed distance)
 * - 1 state with 6 state_pointers (SE(3) tangent space dimension)
 *
 * The Jacobian is computed with respect to the SE(3) tangent vector
 * delta = [omega; rho] (rotation, translation) using right perturbation
 * T' = T * Exp(delta):
 *
 * Let N = Np + Nq, n_R = R^T * N, and u = R^T * (p - t). Then:
 *   - d(r)/d(omega) = n_R^T * [q]_x + N^T * [u]_x   (columns 0-2)
 *   - d(r)/d(rho)   = -(n_R^T + N^T)                 (columns 3-5)
 *
 * where [.]_x denotes the skew-symmetric matrix.
 *
 * @note The p_observations_ptr, q_observations_ptr, np_observations_ptr, and
 *       nq_observations_ptr must point to GPU device memory and remain valid
 *       for the lifetime of this object. The memory layout for each is:
 *       [vec0: 3 floats][vec1: 3 floats]...[vecN-1: 3 floats]
 */
class SymmetricPointToPlaneFactorBatch : public SizedFactorBatch<1, 6> {
  using Base = SizedFactorBatch<1, 6>;
  using Vector3 = Vector<3>;

 public:
  /**
   * @brief Constructs a batch of symmetric point-to-plane factors.
   *
   * @param p_observations_ptr Pointer to GPU device memory containing target
   * points. Must point to at least capacity * 3 floats of allocated memory.
   * @param q_observations_ptr Pointer to GPU device memory containing source
   * points. Must point to at least capacity * 3 floats of allocated memory.
   * @param np_observations_ptr Pointer to GPU device memory containing normal
   * vectors at each target point (in the p frame). Must point to at least
   * capacity * 3 floats of allocated memory.
   * @param nq_observations_ptr Pointer to GPU device memory containing normal
   * vectors at each source point (in the q frame). Must point to at least
   * capacity * 3 floats of allocated memory.
   * @param capacity Number of factors the measurement buffers hold. The active
   *        count starts at 0: call SetNumActiveFactors(n) before evaluating or solving.
   */
  SymmetricPointToPlaneFactorBatch(const Vector3 *p_observations_ptr,
                                   const Vector3 *q_observations_ptr,
                                   const Vector3 *np_observations_ptr,
                                   const Vector3 *nq_observations_ptr, size_t capacity)
      : SizedFactorBatch(capacity),
        p_observations_ptr_(p_observations_ptr),
        q_observations_ptr_(q_observations_ptr),
        np_observations_ptr_(np_observations_ptr),
        nq_observations_ptr_(nq_observations_ptr) {}

  /**
   * @brief Evaluates symmetric point-to-plane residuals and optionally
   * Jacobians.
   *
   * Computes residual = (T@p - T^{-1}@q) . (Nq + Np) for each correspondence
   * in the batch. If jacobians is not nullptr, also computes the 1x6 Jacobian
   * with respect to the SE(3) tangent space.
   *
   * @param residuals Output device pointer for residuals (1 float per
   *                  factor). Can be nullptr to skip residual computation.
   * @param jacobians Output device pointer for Jacobians (1 x 6 = 6 floats per
   *                  factor). Can be nullptr to skip Jacobian computation.
   * @param state_pointers Device pointer to state pointers. Each entry
   *                   points to an SE(3) transform (16 floats) on the device.
   * @param stream CUDA stream for asynchronous execution.
   * @param factor_ids Optional per-item factor index (see
   *                   FactorBatch::Evaluate's item contract).
   * @param num_factor_ids Number of items (the length of factor_ids when it
   *        is given); 0 means NumActiveFactors().
   * @return true on success.
   */
  bool Evaluate(float *residuals, float *jacobians, float const *const *state_pointers,
                cudaStream_t stream, const int *factor_ids = nullptr,
                size_t num_factor_ids = 0) const override;

 private:
  /// Pointer to user-managed device memory containing target points (p).
  const Vector3 *p_observations_ptr_;

  /// Pointer to user-managed device memory containing source points (q).
  const Vector3 *q_observations_ptr_;

  /// Pointer to user-managed device memory containing target normals (Np).
  const Vector3 *np_observations_ptr_;

  /// Pointer to user-managed device memory containing source normals (Nq).
  const Vector3 *nq_observations_ptr_;
};

}  // namespace cunls
