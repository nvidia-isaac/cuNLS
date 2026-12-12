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

class Problem;  // forward declaration; defined in cunls/minimizer/problem/problem.h.

/**
 * @brief The sparsity pattern a solver analyzes (SparseLinearSolver::Analyze):
 * the upper and lower triangles of a symmetric matrix, as scalar CSR or as
 * uniform BSR tiles. Exactly one of the two is set. Its values are not read,
 * but their array must be allocated (some backends size their storage from
 * it). The solver keeps the pointer: the matrix must outlive the solver's use
 * of it.
 */
struct SparsityPattern {
  const CSRSparseMatrix *csr = nullptr;  ///< Scalar pattern, or null.
  /// Block pattern, or null; only for solvers that accept it (AcceptsBlockPattern()).
  const BSRSparseMatrix *bsr = nullptr;
};

/**
 * @brief Where a solver keeps the matrix it factors (SparseLinearSolver::
 * MatrixStorage()): the caller writes the matrix there directly, so no matrix
 * is copied on the solve path.
 *
 * The caller writes value e of the pattern given to Analyze() (scalar CSR:
 * entry e; BSR: tile-major value e, tile t = e / b², entry e % b² row-major in
 * the tile) to `values[slot(e)]`, slot(e) = entry_slot[e] (or entry_slot64[e]),
 * skipping slot -1; with both maps null, slot(e) = e (the storage has the
 * pattern's layout).
 */
struct SolverMatrixStorage {
  /** @brief Device storage the next Factorize() reads (and may overwrite). */
  float *values = nullptr;
  /** @brief Per pattern value: its slot in `values`, or -1 (not stored); null: see entry_slot64. */
  const int *entry_slot = nullptr;
  /** @brief The same as 64-bit slots, for storage of more than 2^31 floats; null if unused. */
  const int64_t *entry_slot64 = nullptr;
};

/**
 * @brief A solver of the sparse symmetric positive (semi)definite system A x = b.
 *
 * Every backend (supernodal sparse Cholesky, block-tridiagonal Cholesky,
 * cuDSS, dense LDLT / Cholesky / QR, block-Jacobi PCG) has the same four steps:
 *
 *   1. Analyze(pattern): once per sparsity pattern (ordering, storage, the
 *      entry map).
 *   2. MatrixStorage(stream): the storage to write A into (zeroed where the
 *      pattern does not reach) and how each pattern value maps into it.
 *   3. Factorize(): factors the written A.
 *   4. Solve(b, x): any number of times with the factorization of step 3.
 *
 * Steps 2-4 repeat for every new matrix with the same pattern. Construction
 * options (SparseLinearSolverConfig) choose the backend's settings, among them
 * whether a failed factorization is detected by a read-back (safety checks).
 */
class SparseLinearSolver {
 public:
  virtual ~SparseLinearSolver() = default;

  /**
   * @brief Whether the backend reads a BSR pattern (any tile size). A backend
   * that does not is only ever given scalar CSR: the caller assembles the
   * matrix natively in that layout (NormalEquations); no conversion runs on
   * the solve path.
   */
  virtual bool AcceptsBlockPattern() const { return false; }

  /**
   * @brief Symbolic setup for `pattern`: called whenever the sparsity pattern
   * changes, before MatrixStorage().
   *
   * @param stream CUDA stream.
   * @param problem The problem the matrix comes from: backends may use its
   *        structure (BlockTridiagonal its stages; BlockSparsePCG its block
   *        sizes); a default Problem for a matrix of no problem.
   * @param pattern The pattern (kept by pointer).
   * @return false if the backend rejects the pattern (the log says why).
   */
  virtual bool Analyze(cudaStream_t stream, const Problem &problem,
                       const SparsityPattern &pattern) = 0;

  /**
   * @brief The storage the caller writes A into before Factorize(), zeroed
   * where no pattern value maps (fill-in, padding); see SolverMatrixStorage.
   * Valid after a successful Analyze() until the next one.
   */
  virtual SolverMatrixStorage MatrixStorage(cudaStream_t stream) = 0;

  /**
   * @brief Factors the matrix written into MatrixStorage().
   *
   * @param stream CUDA stream.
   * @param row_active Device array of one int per row, or nullptr for all: the
   *        rows whose solution the following Solve() calls need (row r when
   *        row_active[r] != 0; the minimizers' running subproblems, which never
   *        couple to the others). A backend may skip the work of the other rows
   *        and leave their solution entries unspecified (BlockSparseCholesky
   *        does); kept by pointer: its contents must stay unchanged until the
   *        next Factorize() (a row idle here has no factor to solve with later).
   * @return false on a failure detected here (a non-positive pivot with
   *         safety checks on; the log says which). Backends that factor
   *         lazily (BlockSparseCholesky, BlockTridiagonal) return true and
   *         report the failure from the first Solve(); BlockSparsePCG has no
   *         factorization. Check both results.
   */
  virtual bool Factorize(cudaStream_t stream, const int *row_active) = 0;

  /**
   * @brief Solves A x = b with the factorization of the last Factorize(); may
   * be called any number of times. After a detected failure (the call that
   * found it, for backends that factor in their first Solve()), every Solve()
   * returns false until the next Factorize(), but still writes `x`: the
   * entries that depend on a failed pivot are non-finite and the others valid.
   * Backends whose factors keep the subproblems apart (BlockSparseCholesky,
   * BlockTridiagonal) so localize a failure to its subproblems; the dense
   * backends write NaN everywhere. A minimizer then rejects the steps of the
   * failed subproblems only.
   *
   * @param stream CUDA stream.
   * @param rhs b, one entry per row.
   * @param[out] x The solution, one entry per row (caller-allocated).
   * @return false on a detected failure.
   */
  virtual bool Solve(cudaStream_t stream, const dvector<float> &rhs, dvector<float> &x) = 0;
};
}  // namespace cunls
