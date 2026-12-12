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
#include "cunls/linear_solver/block_sparse_cholesky_analysis.h"
#include "cunls/linear_solver/sparse_linear_solver_base.h"

namespace cunls {

/**
 * @brief Supernodal sparse Cholesky factorization on the GPU, without
 * external dependencies (no cuDSS).
 *
 * Analyze() finds the supervariables and their graph on the device, then
 * analyzes the graph on the host (internal::AnalyzeCholesky): a fill-reducing
 * ordering, supernodes cut into panels of at most 64 columns, and a level
 * schedule; the map of A's nonzeros into the factor is built on the device.
 * The first Solve() after Factorize() factors A = L Lᵀ and solves with it,
 * all on the device, without host synchronization unless safety checks are
 * on (later solves reuse the stored factors):
 *   - assembly: the lower triangle of A scattered into the panels;
 *   - per level, one kernel factors every panel of the level, one CTA per
 *     64 rows below its diagonal block (blocked by 16 columns in shared
 *     memory; the diagonal block redundantly per CTA), and takes the panel's
 *     step of the forward substitution along (the right-hand side as one
 *     more row); a second kernel applies each panel's update L_b L_bᵀ to the
 *     panels it targets, one CTA per 64 x 64 tile (atomics only where two
 *     panels of the level update the same target);
 *   - backward substitution, level by level in reverse, one CTA per 64 rows
 *     of a panel; the last CTA of a panel solves its diagonal block. A root
 *     panel (no rows below) is solved backward by its factor task instead.
 * Small panels (at most 32 rows: diagonal block plus the rows below it, e.g.
 * the systems of many small independent subproblems) take one warp each
 * instead, in all three steps, with a row per lane in registers, in the levels
 * with at least internal::kCholeskyMinSmallPanelsPerLevel (256) of them (fewer
 * stay on CTAs, which finish them with less latency each). The analysis
 * compiles all of this into a list of launches (internal::CholeskyPlan::program),
 * which every solve replays.
 *
 * Meant for the reduced systems of bundle adjustment (Schur complements),
 * where it replaces a general sparse direct solver: dense covisibility (a
 * few thousand columns, about 20% block fill), banded visual-inertial chains
 * (tens of thousands of columns) and small dense systems.
 *
 * A pivot within 1e-5 of zero relative to its original diagonal entry
 * (about 100 float epsilons) is a rank deficiency (a free gauge of Gauss-Newton): its
 * unknown is fixed at zero, which solves a consistent semidefinite system.
 * A clearly negative or non-finite pivot sets a device flag; with safety
 * checks (the default) Solve() reads it back and returns false. Without them
 * the failure shows up as non-finite values in the result.
 *
 * With Factorize()'s row activity (the minimizers declare the rows of the
 * subproblems still iterating in a partitioned problem), panels whose rows are
 * all idle are skipped, so a batch costs in proportion to its active
 * subproblems.
 */
class BlockSparseCholeskySolver : public SparseLinearSolver {
 public:
  /** @brief `safety_checks`: read the pivot-failure flag back after each factorization. */
  explicit BlockSparseCholeskySolver(bool safety_checks = true);

  /**
   * @brief Analyzes the CSR pattern (host: ordering, panels, the program) and
   * allocates the factor; a BSR pattern is rejected.
   */
  bool Analyze(cudaStream_t stream, const Problem &problem,
               const SparsityPattern &pattern) override;

  /**
   * @brief The panels of L (column-major), zeroed (fill-in starts at 0); the
   * factorization overwrites them. The entry map is the assembly map: each
   * lower-triangle entry of A to its position in the panels of PAPᵀ, -1 for
   * the upper triangle (64-bit for a factor of more than 2^31 entries).
   */
  SolverMatrixStorage MatrixStorage(cudaStream_t stream) override;

  /**
   * @brief Marks the panels for factorization: the next Solve() factors them
   * fused with its forward substitution (the plan's program).
   *
   * @param row_active Rows the following solves need, or nullptr for all: a
   *        panel whose columns are all idle is skipped (not factored, no
   *        updates from it, a zero solution). Exact because a panel never
   *        mixes connected components of the matrix (supernodes merge only
   *        along the elimination tree), and the idle rows of a partitioned
   *        problem are whole subproblems, i.e. whole components.
   */
  bool Factorize(cudaStream_t stream, const int *row_active) override;

  /**
   * @brief The first call after Factorize() factors and solves in one program
   * (with safety checks, then reads the pivot-failure flag back); later calls
   * replay the program without its updates: the factor launches substitute
   * forward with the stored panels (a root, which keeps no factor, factors
   * again from its storage), then the backward launches.
   * A failed factorization (safety checks) returns false from every later
   * call too, until the next Factorize(); the failed subproblems' entries of
   * `x` are non-finite, the others valid.
   */
  bool Solve(cudaStream_t stream, const dvector<float> &rhs, dvector<float> &x) override;

  /** @brief The analysis of the last Analyze() (host side). */
  const internal::CholeskyPlan &Plan() const { return plan_; }

 private:
  /** @brief The plan's program: factorization with the forward substitution, then backward. */
  bool FactorAndSolve(cudaStream_t stream, const dvector<float> &rhs, dvector<float> &result);

  /** @brief Both substitutions with the stored factors. */
  bool SubstituteOnly(cudaStream_t stream, const dvector<float> &rhs, dvector<float> &result);

  internal::CholeskyPlan plan_;      ///< Host analysis.
  bool safety_checks_ = true;        ///< Read back the failure flag after each factorization.
  const int *row_active_ = nullptr;  ///< Factorize(): needed rows, or nullptr for all.
  bool factored_ = false;            ///< The panels hold the factors of the stored matrix.
  /// The factoring Solve() found a failed pivot (safety checks): later solves fail too,
  /// until the next Factorize().
  bool factor_failed_ = false;

  // Device copies of the plan.
  dvector<int> perm_;                              ///< Permuted column -> original column.
  dvector<internal::CholeskyPlan::Panel> panels_;  ///< The panels.
  dvector<int> below_rows_;                        ///< Below rows of all panels.
  dvector<internal::CholeskyPlan::Run> runs_;      ///< Update runs of all panels.
  dvector<int> relmap_;  ///< Target row positions of the runs (built on the device).
  dvector<internal::CholeskyPlan::Task> tasks_;  ///< The tasks of the program's launches.
  dvector<int> assembly_dst_;        ///< Per nonzero of A: its factor offset, or -1 (upper).
  dvector<int64_t> assembly_dst64_;  ///< The same for a factor of more than 2^31 entries.
  bool wide_assembly_ = false;       ///< assembly_dst64_ is in use (not assembly_dst_).
  /// Per permuted column: A's diagonal entry in factor_, or -1 (none, or a leaf panel's column,
  /// which reads it there); empty when every panel is a leaf (nothing to copy).
  dvector<int64_t> diagonal_slot_;

  // Numeric storage.
  dvector<float> factor_;    ///< Panels of L (column-major).
  dvector<float> diagonal_;  ///< Per panel: L_D, column-major (reciprocals on the diagonal).
  dvector<float> original_;  ///< Per column of an updated panel: the diagonal entry of A.
  dvector<float> work_;      ///< Permuted right-hand side, reduced by the forward substitution.
  dvector<float> solution_;  ///< Permuted L^{-1} b, then the solution.
  /// Backward substitution: L_bᵀ x per column (zero between solves).
  dvector<float> accumulator_;
  dvector<int> counter_;       ///< Backward substitution: finished CTAs per panel (zero between).
  dvector<int> failure_;       ///< Set by a non-positive or non-finite pivot.
  pvector<int> failure_host_;  ///< Pinned read-back of failure_.
};

}  // namespace cunls
