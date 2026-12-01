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
#include "cunls/linear_solver/sparse_cholesky.h"
#include "cunls/linear_solver/sparse_linear_solver_base.h"

namespace cunls {

/**
 * @brief Supernodal sparse Cholesky factorization on the GPU, without
 * external dependencies (no cuDSS): the cuNLS linear-solver interface over
 * the sparse Cholesky of cunls/linear_solver/sparse_cholesky.h, which does the work.
 *
 * Initialize() finds the supervariables and their graph on the device, then
 * analyzes the graph on the host (cunls::kernels::AnalyzeSparseCholesky): a fill-reducing
 * ordering, supernodes cut into panels of at most 64 columns, and a level
 * schedule; the map of A's nonzeros into the factor is built on the device.
 * Every Solve() then factors A = L Lᵀ and solves with it, all on the device,
 * without host synchronization unless safety checks are on:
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
 * with at least cunls::kernels::detail::kCholeskyMinSmallPanelsPerLevel (256) of them (fewer
 * stay on CTAs, which finish them with less latency each). The analysis
 * compiles all of this into a list of launches (cunls::kernels::detail::CholeskyPlan::program),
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
 * With SetRowActivity() (the minimizers declare the rows of the subproblems
 * still iterating in a partitioned problem), panels whose rows are all idle
 * are skipped, so a batch costs in proportion to its active subproblems.
 */
class BlockSparseCholeskySolver : public SparseLinearSolver {
 public:
  BlockSparseCholeskySolver();

  /** Not copyable or movable: the factorization (cholesky_) points to this solver's plan_. */
  BlockSparseCholeskySolver(const BlockSparseCholeskySolver &) = delete;
  BlockSparseCholeskySolver &operator=(const BlockSparseCholeskySolver &) = delete;

  using SparseLinearSolver::Initialize;  // the BSR overloads: block storage is not supported

  /** @brief Analyzes the pattern of @p spd_matrix (host) and allocates the factor. */
  bool Initialize(cudaStream_t stream, const Problem &problem, const CSRSparseMatrix &spd_matrix,
                  const dvector<float> &rhs, dvector<float> &result) override;

  /** @brief Skips reading back the pivot-failure flag after each factorization. */
  void DisableSafetyChecks() override { safety_checks_ = false; }

  /**
   * @brief Rows the next Solve() calls need (see
   * SparseLinearSolver::SetRowActivity), or nullptr for all.
   *
   * A panel whose columns are all idle is skipped: not factored, no updates
   * from it, and a zero solution. Exact because a panel never mixes connected
   * components of the matrix (supernodes merge only along the elimination
   * tree), and the idle rows of a partitioned problem are whole subproblems,
   * i.e. whole components.
   */
  void SetRowActivity(const int *row_active) override { row_active_ = row_active; }

  /**
   * @brief The panels of L (column-major), which the factorization overwrites;
   * the entry map is the assembly map: each lower-triangle entry of A to its
   * position in the panels of PAPᵀ, -1 for the upper triangle (64-bit for a
   * factor of more than 2^31 entries).
   */
  SolverMatrixStorage MatrixStorage() override;

  /** @brief Zeroes the panels (fill-in starts at 0). */
  void ClearMatrixStorage(cudaStream_t stream) override;

  /** @brief Factors the panels in MatrixStorage() and solves (see the class comment). */
  bool SolveStoredMatrix(cudaStream_t stream, const dvector<float> &rhs,
                         dvector<float> &result) override;

  /** @brief The analysis of the last Initialize() (host side). */
  const cunls::kernels::detail::CholeskyPlan &Plan() const { return plan_.Detail(); }

 private:
  cunls::kernels::SparseCholeskyPlan plan_;  ///< Host analysis.
  dvector<char> workspace_;                  ///< Device memory of cholesky_ (plan_.WorkspaceBytes).
  cunls::kernels::SparseCholesky cholesky_;  ///< The factorization bound to workspace_.
  bool safety_checks_ = true;                ///< Read back the failure flag after each Solve().
  const int *row_active_ = nullptr;          ///< SetRowActivity(): needed rows, or nullptr for all.
  pvector<int> failure_host_;                ///< Pinned read-back of cholesky_.Failure().
};

}  // namespace cunls
