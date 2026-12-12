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

#include <cuda_runtime.h>

#include "cunls/common/types.h"
#include "cunls/linear_solver/dense_linear_solver_base.h"

namespace cunls {

/**
 * @brief Dense GPU linear solver based on pivoted LDLT factorization.
 *
 * Densifies the symmetric coefficient matrix (from either sparse layout; see
 * DenseLinearSolverBase) and solves A x = b via:
 *  1) Symmetric pivoted LDLT factorization: P^T A P = L D L^T
 *  2) Triangular/diagonal solves in the permuted system
 *  3) Permutation back to the original variable ordering
 *
 * Performance gap: the factorization kernel is slow at moderate sizes. A
 * 250 x 250 system (an MPC horizon of 50 steps) took 3.9 ms per
 * factorization, ~40x the cuSOLVER Cholesky of DenseCholeskySolver (89 µs)
 * on an RTX PRO 5000 Blackwell. Prefer DenseCholesky for SPD systems (or
 * BlockTridiagonal for trajectories) until the kernel is parallelized.
 *
 * Both the factorization and solve phases run as single-block CUDA kernels.
 * Each kernel writes a success/failure flag (1 or 0) into a device-side int
 * buffer.  After both kernels are enqueued, a single cudaMemcpyAsync copies
 * the two flags into a pinned host buffer, followed by a stream
 * synchronization.  This avoids per-kernel sync and gives the caller an
 * accurate bool return from Solve().
 */
class DenseLDLTSolver : public DenseLinearSolverBase {
 public:
  /** @brief `safety_checks`: read the factorization's and the solve's status flags back. */
  explicit DenseLDLTSolver(bool safety_checks = true) : DenseLinearSolverBase(safety_checks) {}

 protected:
  /**
   * @copydoc DenseLinearSolverBase::EnsureBuffersSize
   *
   * Pre-allocates the permutation, the solve scratch vector and the status
   * buffers so that subsequent Solve() calls do not allocate (the factor
   * overwrites the dense matrix in place).
   */
  void EnsureBuffersSize(cudaStream_t stream, size_t n) final;

  /**
   * @brief Pivoted LDLT in place (symmetric, also indefinite); with safety
   * checks, status_[0] is read back (false: a (near-)singular pivot).
   */
  bool Factor(cudaStream_t stream, int n) final;

  /**
   * @brief The permuted triangular / diagonal solves with the factors; with
   * safety checks, status_[1] is read back (false: a zero diagonal).
   */
  bool SolveWithFactors(cudaStream_t stream, int n, const dvector<float> &rhs,
                        dvector<float> &x) final;

 private:
  dvector<int> permutation_;              ///< Pivot permutation vector.
  dvector<float> intermediate_solution_;  ///< Solve scratch: y, then z, then the permuted x.

  /// Device-side kernel status flags (index 0 = factorize, index 1 = solve).
  /// Each kernel writes 1 on success or 0 on failure.
  dvector<int> status_;

  /// Pinned host mirror of status_, used as the destination of a single async
  /// device-to-host copy so that the result can be read on the CPU after one
  /// stream synchronization.
  pvector<int> status_pinned_;
};

}  // namespace cunls
