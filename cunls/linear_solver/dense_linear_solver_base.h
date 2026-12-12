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
#include "cunls/linear_solver/sparse_linear_solver_base.h"

namespace cunls {

/**
 * @brief Shared machinery for the backends that densify before factorizing.
 *
 * DenseLDLTSolver, DenseCholeskySolver and DenseQRSolver all begin by
 * scattering the sparse coefficient matrix into an `n x n` dense buffer and
 * then never look at the sparse form again.  The sparse layout is therefore
 * invisible to them past the first kernel, which is why they accept *both*
 * scalar CSR and block BSR: scattering tiles is if anything simpler than
 * scattering CSR rows, since a tile carries its own `block_size x block_size`
 * geometry and needs no per-row offset indirection.
 *
 * Accepting both matters beyond tidiness.  The Hessian layout is chosen for
 * the problem, and a backend that declines block storage forces the whole
 * assembly onto scalar CSR (see NormalEquations::Initialize) — giving up the
 * block layout's smaller index array and the `BuildSystem` time that goes with
 * it.  A solver that discards the layout one kernel later has no reason to
 * impose that cost.  Of the other backends, BlockSparsePCG accepts block
 * storage too; cuDSS, BlockSparseCholesky and BlockTridiagonal take scalar CSR.
 *
 * The dense buffer holds the matrix row-major.  cuSOLVER and cuBLAS want
 * column-major, but every matrix reaching these solvers is a Gauss-Newton
 * Hessian and therefore symmetric, so the two layouts coincide.  Do not reuse
 * this class for a non-symmetric operator without transposing.
 *
 * Subclasses supply workspace sizing, the factorization (in place, in the
 * dense matrix) and the solve with those factors. The dense entry map and the
 * layout dispatch live here.
 */
class DenseLinearSolverBase : public SparseLinearSolver {
 public:
  /** @brief `safety_checks`: see SparseLinearSolverConfig::safety_checks. */
  explicit DenseLinearSolverBase(bool safety_checks) : safety_checks_(safety_checks) {}

  /**
   * @brief Always true: the sparse layout does not survive the scatter into
   * the dense matrix, so there is nothing for either layout to be better at.
   */
  bool AcceptsBlockPattern() const final { return true; }

  /** @brief The dense entry map of the pattern (CSR or BSR) and the buffers for n rows. */
  bool Analyze(cudaStream_t stream, const Problem &problem, const SparsityPattern &pattern) final;

  /**
   * @brief The dense row-major n x n matrix, zeroed; the entry map sends value
   * (row, col) of the pattern to element row * n + col (64-bit beyond 2^31
   * elements).
   */
  SolverMatrixStorage MatrixStorage(cudaStream_t stream) final;

  /** @brief Factors the dense matrix in place (Factor()). `row_active` is not used. */
  bool Factorize(cudaStream_t stream, const int *row_active) final;

  /** @brief SolveWithFactors() with the factors of the last Factorize(). */
  bool Solve(cudaStream_t stream, const dvector<float> &rhs, dvector<float> &x) final;

 protected:
  /**
   * @brief Allocates the backend's working buffers for an `n x n` system.
   * Called from Analyze(); resize only when `n` changes. @ref dense_matrix_ is
   * sized by this class.
   */
  virtual void EnsureBuffersSize(cudaStream_t stream, size_t n) = 0;

  /**
   * @brief Factors @ref dense_matrix_ (the full symmetric matrix, row-major,
   * n >= 1) in place.
   * @return false on a detected numerical failure (with safety checks).
   */
  virtual bool Factor(cudaStream_t stream, int n) = 0;

  /** @brief x = A⁻¹ b with the factors Factor() left in @ref dense_matrix_. */
  virtual bool SolveWithFactors(cudaStream_t stream, int n, const dvector<float> &rhs,
                                dvector<float> &x) = 0;

  /** @brief Dense row-major matrix, `n * n` floats; Factor() overwrites it with the factors. */
  dvector<float> dense_matrix_;
  /** @brief See SparseLinearSolverConfig::safety_checks. */
  bool safety_checks_ = true;
  /** @brief Rows of the system (Analyze()). */
  size_t num_rows_ = 0;
  /// The last Factorize() detected a failure (safety checks): Solve() writes NaN and fails.
  bool factor_failed_ = false;
  /** @brief Per pattern value: its element of dense_matrix_ (Analyze()). */
  dvector<int> entry_slot_;
  /** @brief The same as 64-bit indices, when n * n exceeds 2^31 (wide_slots_). */
  dvector<int64_t> entry_slot64_;
  /** @brief entry_slot64_ (not entry_slot_) is in use. */
  bool wide_slots_ = false;
};

}  // namespace cunls
