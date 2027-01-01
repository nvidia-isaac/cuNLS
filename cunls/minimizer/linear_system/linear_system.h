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

#include <cstddef>
#include <vector>

#include "cunls/common/types.h"

namespace cunls {

class Problem;

/**
 * @brief How each iteration's linear system is formed and solved
 * (MinimizerOptions::linear_system).
 */
enum class LinearSystemType {
  /**
   * Assemble the full normal equations H = JᵀJ and solve them with
   * MinimizerOptions::sparse_linear_solver_type. Works for every problem.
   */
  Assembled,
  /**
   * Eliminate the state batches of Problem::SetEliminatedStateBatches (the
   * landmarks of a bundle adjustment) with a Schur complement, solve the
   * reduced system of the remaining states with BlockSparseCholeskySolver
   * (sparse_linear_solver_type is not used), and recover the eliminated
   * states per landmark.
   */
  SchurComplement,
  /**
   * Matrix-free Schur complement solved by block-Jacobi preconditioned
   * conjugate gradient (tuned via BlockSparsePCGOptions: max_iterations,
   * relative_tolerance, absolute_tolerance, pivot_floor, check_period).
   * Eliminates the landmark batches of Problem::SetEliminatedStateBatches like
   * SchurComplement without forming off-diagonal blocks of S or its
   * covisibility graph, keeping memory O(observations + states) for large,
   * densely connected bundle adjustment problems. Uses host-polled convergence
   * checks (not CUDA graph-capturable) and whole-batch PCG reductions.
   */
  ImplicitSchur,
};

/**
 * @brief The modifications of H that make the working matrix N of a
 * LinearSystem (see LinearSystem): passed to each LinearSystem::Factorize, so
 * a factorization depends on its arguments only. The vectors stay owned by
 * the caller; they must outlive the following Solve() calls and keep their
 * contents until the next Factorize() (SchurSystem forms its reduced matrix
 * from them in every Solve(); BlockSparseCholesky reads row_active there).
 */
struct SystemModifications {
  /// S: one scale per column, or null for none (ColumnScaling::HessianDiagonal).
  const dvector<float> *column_scale = nullptr;
  /// d: one value per column added to the diagonal of S (H + C) S, or null for none (the
  /// Levenberg-Marquardt damping; the interior point's regularization and bound rows).
  const dvector<float> *damping = nullptr;
  /// m: one value per column, 0 or 1, or null for none; columns with m = 0 get a zero row and
  /// column and a positive diagonal, so their step is 0 (the caller zeroes their right-hand
  /// side). The augmented Lagrangian holds its active bounds this way.
  const dvector<float> *mask = nullptr;
  /// One int per column, or null for all: the columns whose step is needed (row r when
  /// row_active[r] != 0; the subproblems still iterating). The solver may skip the others,
  /// whose step entries are then unspecified.
  const dvector<int> *row_active = nullptr;
  /// Include C, the constraint term of the last AssembleConstraintTerm(), in N.
  bool constraint_term = false;
};

/**
 * @brief Where the minimizer's per-factor Jacobian buffer keeps each residual
 * batch (LinearSystem::Layout()).
 */
struct JacobianLayout {
  /// Floats of the buffer: the Jacobian blocks of every active factor, batches in problem order.
  size_t num_values = 0;
  /// Per residual batch: the order its factors are evaluated in (slot t evaluates factor
  /// order[t]; FactorBatch::Evaluate's factor_ids), or null for the natural order.
  std::vector<const int *> evaluation_order;
};

/**
 * @brief The linear system of one minimizer iteration.
 *
 * Created by the minimizer (MinimizerOptions::linear_system); not meant to be
 * implemented outside the library. Implementations: NormalEquations (the
 * assembled H, solved by a SparseLinearSolver) and SchurSystem (eliminates the
 * landmark states and solves the reduced system).
 *
 * **The working matrix.** Every solve is with
 *
 * @verbatim
 *   N = S (H + C) S + diag(d),   masked by m
 * @endverbatim
 *
 * - H = JᵀJ, the Gauss-Newton Hessian of the factors at the current states,
 *   from their per-factor Jacobian blocks: Assemble(), which also gives the
 *   right-hand side b = -Jᵀr. Assemble may take a subset of the residual
 *   batches (SequentialQuadraticMinimizer assembles its objective without its
 *   constraint batches).
 * - C, the constraint term: JᵀJ of another subset of residual batches, the
 *   rows their Jacobian slots hold at that moment: AssembleConstraintTerm().
 *   SequentialQuadraticMinimizer's interior point writes its constraint rows
 *   weighted by the current interior-point weights, √W a, into those slots,
 *   so C = AᵀWA. It changes every interior-point iteration while H stays the
 *   same for the whole QP; keeping the two apart means H is assembled once per
 *   SQP iteration and only the constraint rows per interior-point iteration,
 *   and H stays available alone (MultiplyHessian(), the QP's residuals).
 *   Included only with SystemModifications::constraint_term.
 * - S, d, m (and the needed rows): SystemModifications, passed to
 *   Factorize().
 *
 * **The steps.** Initialize() once per problem structure (the pattern of H,
 * the assembly maps, the solver's analysis); per linearization Assemble()
 * (and AssembleConstraintTerm()); per working matrix Factorize(stream,
 * modifications); then Solve() any number of times with that factorization.
 * A new damping, mask or constraint term needs a new Factorize(), not a new
 * Assemble(): H is never modified.
 */
class LinearSystem {
 public:
  virtual ~LinearSystem() = default;

  /**
   * @brief Symbolic setup for `problem`: the sparsity pattern of H, the
   * assembly maps and the solver's analysis. Called whenever the problem's
   * structure changes, before anything else.
   *
   * @param stream CUDA stream.
   * @param problem The problem; its free tangent columns are laid out by state
   *        batch (see ComputeStateColumnOffsets).
   * @param num_cols Number of free tangent columns.
   * @param reorderable Per residual batch: whether its Jacobians can be
   *        evaluated in a different order (analytic Jacobians; numeric
   *        differentiation keeps the natural order); see Layout().
   * @throws std::runtime_error if the solver rejects the pattern.
   */
  virtual void Initialize(cudaStream_t stream, const Problem &problem, int num_cols,
                          const std::vector<bool> &reorderable) = 0;

  /** @brief The layout of the Jacobian buffer Assemble() reads (valid after Initialize()). */
  virtual const JacobianLayout &Layout() const = 0;

  /**
   * @brief Builds H and b = -Jᵀr at the current states.
   *
   * @param stream CUDA stream.
   * @param problem The problem of Initialize().
   * @param jacobians Per-factor row-major Jacobian blocks (Layout()), residual
   *        batches concatenated in problem order. Kept by pointer: must stay
   *        unchanged until the next Assemble().
   * @param residuals Residuals, laid out the same way; kept like `jacobians`.
   * @param[out] rhs b, one entry per free tangent column (unscaled, unmasked).
   * @param batches Residual batches to include (`(*batches)[i]` for batch i),
   *        or nullptr for all; the others contribute nothing to H and b. Only
   *        NormalEquations accepts a subset; SchurSystem throws
   *        std::invalid_argument.
   */
  virtual void Assemble(cudaStream_t stream, const Problem &problem, const float *jacobians,
                        const float *residuals, dvector<float> &rhs,
                        const std::vector<bool> *batches = nullptr) = 0;

  /**
   * @brief Builds C = Σ JᵀJ over the residual batches with `batches[i]` true,
   * from `jacobians` (laid out as in Assemble(); not kept). H is unchanged; a
   * later call replaces C.
   *
   * @throws std::logic_error from SchurSystem (it has no assembled H).
   */
  virtual void AssembleConstraintTerm(cudaStream_t stream, const float *jacobians,
                                      const std::vector<bool> &batches);

  /**
   * @brief Factors N for `modifications` (see the class description).
   * @return false on a failure detected here (a singular N with safety checks
   *         on); lazy backends and SchurSystem report it from Solve()
   *         instead (see SparseLinearSolver::Factorize): check both results.
   */
  virtual bool Factorize(cudaStream_t stream, const SystemModifications &modifications) = 0;

  /**
   * @brief Solves N z = rhs with the factorization of the last Factorize();
   * any number of times.
   *
   * @param stream CUDA stream.
   * @param rhs The right-hand side, already scaled and masked by the caller.
   * @param[out] step z, in scaled coordinates (the caller maps it back: δ = S z).
   *        Also written after a failure (here or in Factorize()): its entries
   *        that depend on a failed pivot are non-finite, the others valid
   *        (SparseLinearSolver::Solve), so a minimizer rejects only the steps
   *        of the failed subproblems.
   * @return false on a detected failure.
   */
  virtual bool Solve(cudaStream_t stream, const dvector<float> &rhs, dvector<float> &step) = 0;

  /** @brief y = H x with the H of the last Assemble() (undamped, unscaled, without C). */
  virtual void MultiplyHessian(cudaStream_t stream, const dvector<float> &x,
                               dvector<float> &y) const = 0;

  /** @brief diag(H), unscaled and undamped, one entry per column. */
  virtual void HessianDiagonal(cudaStream_t stream, dvector<float> &diagonal) const = 0;
};

}  // namespace cunls
