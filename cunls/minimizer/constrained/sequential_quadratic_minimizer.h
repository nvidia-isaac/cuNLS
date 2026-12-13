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

#include <string>
#include <vector>

#include "cunls/common/profiler.h"
#include "cunls/common/types.h"
#include "cunls/minimizer/constrained/interior_point_qp.h"
#include "cunls/minimizer/minimizer.h"
#include "cunls/minimizer/problem/minimizer_state.h"
#include "cunls/minimizer/problem_partition.h"
#include "cunls/state/state_batch_ops.h"

namespace cunls {

/**
 * @brief Options of SequentialQuadraticMinimizer.
 *
 * base_options sets the linear solver, the Jacobian mode and the budget:
 *
 * - base_options.max_num_iterations: SQP iterations (one QP and one line
 *   search each) of a call. Default here: 30
 * - base_options.max_line_search_steps: halvings of the step along the QP
 *   direction when the full step does not lower a subproblem's merit
 *   function. Default here: 5
 * - base_options.state_tolerance: a feasible subproblem whose squared QP step
 *   norm falls below it has converged (a QP that finished, not one cut off at
 *   qp_iterations). Default: 1e-6
 * - base_options.max_consecutive_rejected_steps: a subproblem that makes no
 *   progress this many iterations in a row, plus the damping's escalation
 *   room (see initial_lambda), stops; 0 never stops a subproblem for that.
 *   Default: 5
 * - base_options.real_time: exactly max_num_iterations SQP iterations,
 *   qp_iterations interior-point iterations and max_line_search_steps + 1
 *   line-search evaluations (the full step, then each halving), no host
 *   synchronization, the outcome of each
 *   subproblem on the device (SubproblemTerminationReasons(), NotDetermined
 *   for those still iterating) and NaN costs in the summary. With
 *   reuse_structure, a call on a structure Initialize() set up allocates
 *   nothing and can be captured in a CUDA graph, unless a constraint batch is
 *   numerically differentiated (that is rejected during a capture).
 * - base_options.reuse_structure: see MinimizerOptions::reuse_structure.
 * - base_options.jacobian_mode / numeric_diff_options: apply to constraint
 *   batches too (their scaled rows are differentiated).
 *
 * base_options.linear_system must be LinearSystemType::Assembled and
 * base_options.column_scaling ColumnScaling::None (the interior point adds
 * its row weights to the assembled normal equations).
 */
struct SequentialQuadraticMinimizerOptions {
  /** @brief The defaults above (30 SQP iterations, 5 line-search steps). */
  SequentialQuadraticMinimizerOptions() {
    base_options.max_num_iterations = 30;
    base_options.max_line_search_steps = 5;
  }

  /** @brief Linear solver, Jacobian mode and budget; see the struct description. */
  MinimizerOptions base_options;

  /**
   * @brief A subproblem is feasible when every scaled constraint row satisfies
   * |c| <= tol (equalities) or c <= tol (inequalities). Default: 1e-4
   */
  float constraint_tolerance = 1e-4f;

  /**
   * @brief Interior-point iterations of one QP at most (exactly this many in
   * real time). Each assembles the constraint rows' part of the normal
   * equations and solves them twice (predictor and corrector). Default: 25
   */
  size_t qp_iterations = 25;

  /**
   * @brief A subproblem's QP is solved when its average complementarity
   * (slack times multiplier over its rows) falls below this; its interior
   * point then stops while the others continue. Default: 1e-7
   */
  float qp_tolerance = 1e-7f;

  /**
   * @brief Initial price M of a unit violation of a linearized constraint row
   * in the QP (elastic mode, an l1 penalty), per subproblem: a linearization
   * with no feasible step still gives the step that violates the rows least.
   * A subproblem whose multipliers reach M while its violation stops falling
   * (the solution needs a larger multiplier) multiplies its M by 10, up to
   * max_elastic_penalty. A low start lets the first, far-from-feasible QPs
   * trade some violation for objective decrease; across the benchmark cases
   * 10 needs fewer iterations and reaches lower objectives than 100.
   * Default: 10
   */
  float initial_elastic_penalty = 10.f;

  /**
   * @brief Largest elastic penalty M a subproblem grows to (see
   * initial_elastic_penalty); a subproblem still infeasible and without
   * progress at it stops as TerminationReason::Infeasible. Default: 1e6
   */
  float max_elastic_penalty = 1e6f;

  /**
   * @brief Added to the diagonal of the normal equations: keeps them positive
   * definite when the objective does not constrain every state. Default: 1e-6
   */
  float regularization = 1e-6f;

  /**
   * @brief A feasible subproblem has also converged when the objective change
   * its QP predicts, |gᵀδ + ½ δᵀHδ|, is below this fraction of its objective:
   * the step is float32 noise of a solved QP (as
   * LevenbergMarquardtMinimizerOptions::relative_reduction_tolerance; both
   * report TerminationReason::RelativeReductionTolerance). Default: 1e-6
   */
  float relative_reduction_tolerance = 1e-6f;

  /**
   * @brief Start each QP's interior point from the previous QP's multipliers
   * and elastic slacks (shifted into the interior, the slacks recomputed for
   * the new linearization) instead of the centred cold start; also across
   * calls with base_options.reuse_structure on the same structure. The first
   * QP after a setup starts cold.
   * Default: false
   */
  bool qp_warm_start = false;

  /**
   * @brief Initial damping λ of every subproblem's QP (λI added to its
   * Hessian, as LevenbergMarquardtMinimizerOptions::initial_lambda). A step
   * the line search rejects multiplies λ by 10 (at least to 1e-4); an
   * accepted step sets it to the curvature the model missed along the step
   * (the secant curvature less δᵀHδ, per unit ‖δ‖²), never below 0.3 λ. λ
   * never exceeds 1e8. The Gauss-Newton QP does not see the constraints'
   * curvature, and the damping turns rejected steps into shorter, steeper
   * ones. Its escalation room (12 rejections) is added to a positive
   * base_options.max_consecutive_rejected_steps. Default: 1e-6
   */
  float initial_lambda = 1e-6f;
};

/**
 * @brief Sequential quadratic programming (SQP) for least-squares objectives
 * with constraint batches and box-bounded states, beside
 * AugmentedLagrangianMinimizer (a Minimizer).
 *
 * Minimizes ½ Σ ρ(‖r‖²) of the non-constraint factors subject to the rows of
 * every ConstraintFactorBatchBase (scaled c(x) = 0 or c(x) <= 0) and the box
 * bounds of the states (BoxBoundedStates). Each iteration, per subproblem:
 *   1. linearizes the objective (Gauss-Newton: H = JᵀJ, g = Jᵀr; the system is
 *      built without the constraint batches) and the constraints (A = ∂c/∂x,
 *      c, read through ConstraintFactorBatchBase::EvaluateConstraint) at the
 *      current states;
 *   2. solves the QP  min ½ δᵀ(H + (ε + λ)I)δ + gᵀδ  s.t. Aδ <= -c (Aδ = -c
 *      for equalities), lower <= x + δ <= upper (λ: a per-subproblem damping,
 *      see SequentialQuadraticMinimizerOptions::initial_lambda), by a
 *      primal-dual interior point (Mehrotra predictor-corrector) on the
 *      problem's own linear system: H is assembled once per SQP iteration, the
 *      weighted constraint rows AᵀQ⁻¹A are its constraint term
 *      (LinearSystem::AssembleConstraintTerm) in every interior-point iteration, and H d
 *      comes from the assembled H. Linearized constraint rows are elastic
 *      (SequentialQuadraticMinimizerOptions::initial_elastic_penalty), so the QP
 *      always has a solution; bounds are hard;
 *   3. takes the step, halved while it does not lower the l1 merit function
 *      f(x) + ν Σ violation (ν above the QP's multipliers);
 *   4. stops when feasible and stationary (a negligible QP step, or a
 *      negligible predicted decrease), or when it makes no progress.
 * Every decision is taken per subproblem on the device; a subproblem never
 * waits for another. Outcome per subproblem (SubproblemTerminationReasons()):
 * StateTolerance (feasible, negligible QP step), RelativeReductionTolerance
 * (feasible, negligible predicted decrease), NoCostDecrease (feasible, no
 * more progress), Infeasible (no progress while infeasible), NonFiniteCost
 * (a non-finite cost or constraint value), NonFiniteStep (its QP kept
 * failing: a failed factorization or a non-finite direction, even at the
 * largest damping; the QP detects failures by their non-finite directions,
 * which BlockSparseCholesky and BlockTridiagonal confine to the failed
 * subproblem and the dense solvers spread to all; cuDSS and BlockSparsePCG
 * may return finite values), MaxIterations (still iterating at the end of a converging
 * call), NoFreeStates (also checked for feasibility: an infeasible problem
 * without free states is Infeasible). MinimizerSummary::num_iterations counts
 * the SQP iterations, num_inner_iterations the interior-point ones. Unlike the
 * augmented Lagrangian, the objective carries no penalty term (only the
 * elastic price M of the QP's linearized rows grows, see
 * initial_elastic_penalty): the constraints hold to constraint_tolerance once
 * the iteration converges, in float32.
 *
 * Constraint batches are read only through EvaluateConstraint (their values
 * and Jacobians, numerically differentiated for kNumeric batches); their
 * penalties are not used. At the end of every call the multipliers of the
 * final QP are written to each batch's Multipliers() (one per row, natural
 * factor order, for the scaled rows s·c: μ >= 0 for inequalities, λ for
 * equalities). Constraint batches may not have a robust loss.
 */
class SequentialQuadraticMinimizer : public Minimizer {
 public:
  /**
   * @throws std::invalid_argument for options out of range (constraint_tolerance,
   *         initial_elastic_penalty, regularization not positive;
   *         relative_reduction_tolerance, qp_tolerance, initial_lambda negative;
   *         max_elastic_penalty below initial_elastic_penalty; qp_iterations or
   *         base_options.max_num_iterations 0), a linear_system other than
   *         Assembled, or column scaling.
   */
  explicit SequentialQuadraticMinimizer(
      const SequentialQuadraticMinimizerOptions &options = SequentialQuadraticMinimizerOptions());

  /**
   * @brief Minimizes the objective subject to the constraints, starting from
   * the problem's states (bounded components are first clamped into their
   * box). On return the problem's states hold the result. Enqueues work on
   * `stream` and synchronizes it before returning (several times per
   * iteration, unless real time).
   *
   * @throws std::invalid_argument if a constraint batch has a robust loss,
   *         the problem's sizes are invalid, or `stream` is being captured
   *         and the call would synchronize (see
   *         SequentialQuadraticMinimizerOptions::base_options).
   * @throws std::runtime_error if the linear solver rejects the system or a
   *         factor fails to evaluate.
   */
  MinimizerSummary Minimize(cudaStream_t stream, Problem &problem) override;

  /**
   * @brief Sets the problem's structure up without solving: the part of a
   * first Minimize() call that synchronizes (Hessian pattern, the solver's
   * analysis, constraint row maps, buffers). Optional; call it before
   * capturing Minimize() in a CUDA graph. Leaves the states unchanged.
   *
   * @throws std::invalid_argument as Minimize(), or if `stream` is being captured.
   */
  void Initialize(cudaStream_t stream, const Problem &problem) override;

  /** @copydoc Minimizer::SubproblemTerminationReasons */
  const int *SubproblemTerminationReasons() const override { return status_.data(); }

  /**
   * @brief Device array of NumSubproblems() floats: each subproblem's largest
   * scaled constraint violation at the last call's final states (0 without
   * constraint batches).
   */
  const float *SubproblemViolations() const { return violation_max_.data(); }

  /** @copydoc Minimizer::NumSubproblems */
  size_t NumSubproblems() const override { return num_problems_; }

 private:
  /** @brief The setup of Initialize() without its checks. */
  void SetUp(cudaStream_t stream, const Problem &problem);

  /**
   * @brief Per subproblem: the objective (into `objective`) and the sum and
   * largest constraint violation (into `violation_sum`, `violation_max`) at
   * `state`.
   */
  void EvaluateMerit(cudaStream_t stream, const Problem &problem, const MinimizerState &state,
                     float *objective, float *violation_sum, float *violation_max);

  const SequentialQuadraticMinimizerOptions options_;  ///< Fixed at construction.
  internal::MinimizerStructure structure_;             ///< Cached setup of the last problem.
  internal::MinimizerSystem system_;                   ///< Linearization, linear system, step.
  internal::MinimizerScratch scratch_;                 ///< Buffers of the shared helpers.
  StateBatchOps state_ops_;                            ///< Manifold plus and tangent layout.
  ProblemPartition partition_;                         ///< Subproblem maps (RowProblem, sums).
  internal::ConstraintRows rows_;                      ///< Constraint rows and bounds as QP pairs.
  internal::InteriorPointQp qp_;                       ///< The QP solver.
  MinimizerState current_;                             ///< States of the iterate.
  MinimizerState trial_;                               ///< States of a line-search trial.
  size_t num_problems_ = 0;                            ///< Subproblems of the last setup.
  int device_ = -1;                                    ///< Device of the buffers.

  dvector<float> neg_gradient_;       ///< -g of the objective at the iterate.
  dvector<float> curvature_step_;     ///< H δ (predicted decrease).
  dvector<float> scaled_step_;        ///< α δ of a line-search trial.
  dvector<float> merit_costs_;        ///< Per factor (cost layout); constraint segments stay zero.
  dvector<float> merit_scratch_;      ///< Residuals, then the loss workspace, of one batch.
  size_t merit_residual_floats_ = 0;  ///< Residual part of merit_scratch_.
  dvector<int> row_active_;           ///< Per column: its subproblem is running.
  dvector<int> qp_active_;            ///< Per subproblem: running (its QP is solved).

  // Per subproblem.
  dvector<float> nu_;                                         ///< Merit weight ν.
  dvector<float> objective_, violation_sum_, violation_max_;  ///< At the iterate.
  dvector<float> previous_objective_;                         ///< Before the last step.
  dvector<float> previous_violation_;                         ///< Σ violation before it.
  dvector<float> previous_violation_max_;  ///< Largest violation before the step.
  dvector<float> penalty_;                 ///< Elastic penalty M.
  dvector<float> trial_objective_, trial_violation_sum_, trial_violation_max_;
  dvector<float> alpha_, accepted_alpha_;  ///< Line search.
  dvector<float> step_squared_;            ///< ‖δ‖² of the QP step.
  dvector<float> curvature_;               ///< δᵀHδ.
  dvector<int> status_, stalled_;          ///< Outcome, iterations without progress.
  dvector<float> lambda_;                  ///< QP damping λ.
  dvector<float> predicted_;               ///< QP's predicted objective decrease.
  dvector<float> d_out_;                   ///< Read-back slots.
  PinnedVector<float> h_out_;              ///< Host mirror of d_out_.
  profiler::Domain profiler_domain_{"SequentialQuadraticMinimizer"};
};

}  // namespace cunls
