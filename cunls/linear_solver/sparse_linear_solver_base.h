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

#include <cstdint>

#include "cunls/common/types.h"

namespace cunls {

class Problem;  // forward declaration; defined in cunls/minimizer/problem.h.

/**
 * @brief Where a solver keeps the matrix it factors (SparseLinearSolver::
 * MatrixStorage()), so the caller writes the matrix there directly instead of
 * handing over a CSR / BSR matrix that the solver copies.
 *
 * The caller writes value e of the pattern given to Initialize() (scalar CSR:
 * entry e; BSR: tile-major value e, tile t = e / b², entry e % b² row-major in
 * the tile) to `values[slot(e)]`, slot(e) = entry_slot[e] (or entry_slot64[e]),
 * skipping slot -1; with both maps null, slot(e) = e (the storage has the
 * pattern's layout). Slots no entry maps to (fill-in, padding) are zeroed by
 * ClearMatrixStorage().
 */
struct SolverMatrixStorage {
  /** @brief Device storage the next SolveStoredMatrix() reads (and may overwrite). */
  float *values = nullptr;
  /** @brief Per pattern value: its slot in `values`, or -1 (not stored); null: see entry_slot64. */
  const int *entry_slot = nullptr;
  /** @brief The same as 64-bit slots, for storage of more than 2^31 floats; null if unused. */
  const int64_t *entry_slot64 = nullptr;
};

/**
 * @brief Base class for solvers of the sparse symmetric system `A x = b`.
 *
 * Derived classes implement specific strategies (supernodal sparse Cholesky,
 * block-tridiagonal Cholesky, cuDSS direct factorization, dense pivoted LDLT /
 * Cholesky / QR, block-Jacobi PCG).
 *
 * Every backend has the same contract, so they are interchangeable:
 * Initialize() analyzes the pattern of `A`; MatrixStorage() exposes where the
 * solver keeps the matrix and how each pattern value maps into it;
 * SolveStoredMatrix() factors what was written there and solves. The caller
 * (@ref NormalEquations) writes the working matrix straight into that storage,
 * so no matrix is copied on the solve path. Solve(matrix) is the convenience
 * form that copies a matrix in and solves.
 *
 * The pattern arrives in one of two layouts, and every backend must accept at
 * least scalar CSR: Initialize is pure virtual for @ref CSRSparseMatrix and
 * defaulted for @ref BSRSparseMatrix.  A backend opts into the block form by
 * overriding @ref SupportsBlockStorage together with the BSR Initialize; one
 * that does not is never handed a BSR matrix. The layout is decided once per
 * problem in @ref NormalEquations, and no conversion between the two ever runs
 * on the solve path.
 *
 * Initialize receives the originating @ref Problem so solvers can adapt
 * to its block / factor-graph structure (e.g.
 * @ref BlockSparsePCGSolver reads each state batch's @c TangentSize to
 * build its block-Jacobi preconditioner without a downcast at the call
 * site).  Solvers that don't care can simply ignore the argument.
 */
class SparseLinearSolver {
 public:
  /**
   * @brief Performs setup work for the linear system.
   *
   * Typically runs symbolic analysis of the sparsity pattern; some modes may
   * also perform an initial numerical factorization. Must be called once
   * whenever the matrix structure changes, before any call to Solve.
   *
   * Both @p rhs and @p result must be pre-allocated with the same number of
   * elements as the number of rows in @p spd_matrix; the solver does not
   * resize them.
   *
   * @param stream     CUDA stream for asynchronous GPU operations.
   * @param problem    The originating optimization problem.  Solvers may use
   *                   its state-batch structure to specialize their setup
   *                   (e.g. derive a block-Jacobi preconditioner layout).
   *                   Pass a default-constructed @ref Problem when calling
   *                   on a raw matrix that wasn't produced by cuNLS factors.
   * @param spd_matrix The coefficient matrix A in CSR format.
   * @param rhs        The right-hand side vector b (size must equal matrix
   *                   rows).
   * @param result     Output vector x (size must equal matrix rows).
   * @return true on success, false if a dimension mismatch is detected.
   */
  virtual bool Initialize(cudaStream_t stream, const Problem &problem,
                          const CSRSparseMatrix &spd_matrix, const dvector<float> &rhs,
                          dvector<float> &result) = 0;

  /**
   * @brief Solves A x = b for a matrix with the pattern given to Initialize().
   *
   * The default copies A into MatrixStorage() (ClearMatrixStorage(), then
   * every value through the entry map) and calls SolveStoredMatrix(); a
   * solver that can read A where it is may override it. Both @p rhs and
   * @p result must be pre-allocated with the number of rows of @p spd_matrix.
   *
   * @param stream CUDA stream for asynchronous GPU operations.
   * @param spd_matrix The coefficient matrix A in CSR format.
   * @param rhs The right-hand side vector b (size must equal matrix rows).
   * @param result Output vector x (size must equal matrix rows).
   * @return true on success, false if a dimension mismatch is detected.
   */
  virtual bool Solve(cudaStream_t stream, const CSRSparseMatrix &spd_matrix,
                     const dvector<float> &rhs, dvector<float> &result);

  /**
   * @brief Whether this backend can consume a block-stored matrix directly.
   *
   * The Hessian of a factor graph is naturally block structured, and assembling
   * it that way keeps one column index per tile instead of one per scalar
   * entry.  Backends that say yes get the block form.
   *
   * Backends that say no are not handed a converted copy — no BSR-to-CSR
   * expansion runs anywhere on the solve path.  Instead the Hessian is
   * assembled *natively* in scalar CSR for them (see NormalEquations), which is
   * their optimum: the block layout's saving is the index array, and
   * materializing scalar indices for a CSR-only backend would give that saving
   * straight back plus a per-iteration value permutation.
   *
   * The layout is therefore a property of the problem, and this method is a
   * veto, not a request.  Vetoing costs the block-storage delta only — the
   * smaller index array and the assembly time that comes with it — never the
   * much larger block-wise *assembly* win, which is layout-independent and
   * which every backend gets unconditionally.
   */
  virtual bool SupportsBlockStorage() const { return false; }

  /** @brief BSR counterpart of Initialize; only called when supported. */
  virtual bool Initialize(cudaStream_t /*stream*/, const Problem & /*problem*/,
                          const BSRSparseMatrix & /*spd_matrix*/, const dvector<float> & /*rhs*/,
                          dvector<float> & /*result*/) {
    return false;
  }

  /** @brief BSR counterpart of Solve (same default); only called when supported. */
  virtual bool Solve(cudaStream_t stream, const BSRSparseMatrix &spd_matrix,
                     const dvector<float> &rhs, dvector<float> &result);

  /**
   * @brief Advisory request to skip post-factorization safety checks.
   *
   * The dense backends, BlockSparseCholesky and BlockTridiagonal copy a
   * device-side status flag back to the host after factorization and
   * synchronize the stream to detect singular or non-positive-definite
   * matrices.  Exception: BlockSparseCholesky treats a pivot within 1e-5 of
   * zero (relative to its diagonal entry) as a rank deficiency and fixes that
   * unknown at zero, even with the checks on, so a successful solve does not
   * prove the system was fully constrained.  Skipping that removes a device-to-host
   * memcpy, a stream synchronization, and (for LDLT) in-kernel pivot checks,
   * which can be a significant fraction of the solve time for small systems.
   *
   * Backends with no such phase — cuDSS, which reports through its own status,
   * and the PCG solver, which has no factorization — ignore this.  It is a
   * hint, not a contract; see DenseLinearSolverBase for the implementation.
   */
  virtual void DisableSafetyChecks() {}

  /**
   * @brief Advisory: the rows whose solution the next Solve() calls need.
   *
   * @p row_active is a device array of one int per row (nullptr: every row is
   * needed); row r is needed when row_active[r] != 0. The minimizers declare
   * the rows of the subproblems still iterating in a partitioned problem
   * (LinearSystem::SetRowActivity): the solution entries of the other rows
   * are never used, so a solver may skip their work and leave those entries
   * unspecified. The rows of a skipped subproblem never couple to needed rows
   * (subproblems are independent). Kept by pointer until the next call.
   *
   * BlockSparseCholeskySolver skips its panels whose rows are all idle
   * (factorization, updates and substitutions); the other backends ignore it.
   */
  virtual void SetRowActivity(const int * /*row_active*/) {}

  /**
   * @brief The solver's storage of the matrix and the map from the values of
   * the pattern given to Initialize() into it (see SolverMatrixStorage).
   * Valid after a successful Initialize() until the next one. The caller
   * (NormalEquations) writes each system there and calls
   * SolveStoredMatrix(), so no matrix is copied on the solve path.
   */
  virtual SolverMatrixStorage MatrixStorage() = 0;

  /**
   * @brief Zeroes the storage before the caller writes the pattern's values:
   * the slots no value maps to (fill-in, padding) must be zero for the solve.
   * A storage that every value maps to may do nothing. Asynchronous on
   * `stream`.
   */
  virtual void ClearMatrixStorage(cudaStream_t stream) = 0;

  /**
   * @brief Factors the matrix in MatrixStorage() (written since the last
   * ClearMatrixStorage()) and solves for `rhs`. The storage may be
   * overwritten by the factors. Same results and checks as Solve().
   */
  virtual bool SolveStoredMatrix(cudaStream_t stream, const dvector<float> &rhs,
                                 dvector<float> &result) = 0;

  /**
   * @brief Solves for another right-hand side with the factors of the last
   * SolveStoredMatrix() (the matrix unchanged since), without factoring again
   * (SequentialQuadraticMinimizer's predictor and corrector share one matrix).
   * Same row activity as that call.
   *
   * @return false when the backend keeps no factors (the default): the caller
   *         then writes the matrix again and calls SolveStoredMatrix(), with
   *         the same result.
   */
  virtual bool SolveFactored(cudaStream_t /*stream*/, const dvector<float> & /*rhs*/,
                             dvector<float> & /*result*/) {
    return false;
  }

  /** @brief Virtual destructor for proper cleanup of derived solver instances.
   */
  virtual ~SparseLinearSolver() = default;
};
}  // namespace cunls
