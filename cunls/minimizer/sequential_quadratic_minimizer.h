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
#include "cunls/minimizer/interior_point_qp.h"
#include "cunls/minimizer/minimizer.h"
#include "cunls/minimizer/minimizer_state.h"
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
 *   norm falls below it has converged. Default: 1e-6
 * - base_options.max_consecutive_rejected_steps: a subproblem that makes no
 *   progress this many iterations in a row, plus the damping's escalation
 *   room (see initial_damping), stops. Default: 5
 * - base_options.real_time: exactly max_num_iterations SQP iterations,
 *   qp_iterations interior-point iterations and max_line_search_steps
 *   line-search evaluations, no host synchronization, one status per
 *   subproblem on the device (SubproblemStatus()) and NaN costs in the
 *   summary. With reuse_structure, a call on a structure Initialize() set up
 *   allocates nothing and can be captured in a CUDA graph.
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
  float elastic_penalty = 10.f;

  /**
   * @brief Largest elastic penalty M a subproblem grows to (see
   * elastic_penalty); a subproblem still infeasible and without progress at
   * it stops as kInfeasible. Default: 1e6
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
   * the step is float32 noise of a solved QP. Default: 1e-6
   */
  float relative_decrease_tolerance = 1e-6f;

  /**
   * @brief Start each QP's interior point from the previous QP's multipliers
   * and elastic slacks (shifted into the interior, the slacks recomputed for
   * the new linearization) instead of the centred cold start; also across
   * calls on the same structure. The first QP after a setup starts cold.
   * Default: false
   */
  bool qp_warm_start = false;

  /**
   * @brief Initial damping λ of every subproblem's QP (λI added to its
   * Hessian, as Levenberg-Marquardt does). A step the line search rejects
   * multiplies it by 10 (at least to 1e-4, at most 1e8), an accepted step by
   * 0.3: the Gauss-Newton QP does not see the constraints' curvature, and the
   * damping turns rejected steps into shorter, steeper ones. Its escalation
   * room (12 rejections) is added to base_options.max_consecutive_rejected_steps.
   * Default: 1e-6
   */
  float initial_damping = 1e-6f;
};

/** @brief Outcome of SequentialQuadraticMinimizer, per subproblem and for a call. */
enum class SequentialQuadraticMinimizerStatus {
  /// Feasible and stationary: the QP step fell below state_tolerance, or its
  /// predicted objective decrease below relative_decrease_tolerance.
  kConverged = 0,
  kMaxIterations = 1,  ///< Still iterating when the iteration budget ended.
  /// No step makes progress while the constraints do not hold: the constraints
  /// cannot be met together near this point (or need a multiplier above
  /// max_elastic_penalty).
  kInfeasible = 2,
  kFailed = 3,  ///< A non-finite cost, constraint value or step.
  /// Not checked: a real-time call reads nothing back (the per-subproblem
  /// statuses are on the device).
  kNotDetermined = 4,
};

/** @brief Result of SequentialQuadraticMinimizer::Minimize. */
struct SequentialQuadraticMinimizerSummary {
  /** @brief The most severe subproblem outcome; see #message. */
  SequentialQuadraticMinimizerStatus status = SequentialQuadraticMinimizerStatus::kNotDetermined;
  /** @brief SQP iterations performed. */
  size_t num_iterations = 0;
  /** @brief Interior-point iterations performed, summed over the SQP iterations. */
  size_t num_qp_iterations = 0;
  /** @brief Largest violation (see constraint_tolerance) over all rows and subproblems. */
  float max_violation = 0.f;
  /** @brief Objective (the cost of the non-constraint factors) before the call. */
  float initial_cost = 0.f;
  /** @brief Objective after the call. */
  float final_cost = 0.f;
  /** @brief Subproblems in total (Problem::NumProblems()). */
  size_t num_problems = 1;
  /** @brief Subproblems that converged (kConverged). */
  size_t num_converged = 0;
  /** @brief Subproblems stopped as locally infeasible (kInfeasible). */
  size_t num_infeasible = 0;
  /** @brief Subproblems stopped on a non-finite value (kFailed). */
  size_t num_failed = 0;
  /** @brief One or two sentences: the outcome and, when not converged, what to try. */
  std::string message;
  /** @brief Wall time of the Minimize() call in milliseconds. */
  double solve_time_ms = 0.0;
  /** @brief status == kConverged. */
  bool Converged() const { return status == SequentialQuadraticMinimizerStatus::kConverged; }
};

/**
 * @brief Sequential quadratic programming (SQP) for least-squares objectives
 * with constraint batches and box-bounded states: a minimizer of its own,
 * beside GaussNewtonMinimizer, LevenbergMarquardtMinimizer and
 * AugmentedLagrangianMinimizer.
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
 *      see SequentialQuadraticMinimizerOptions::initial_damping), by a
 *      primal-dual interior point (Mehrotra predictor-corrector) on the
 *      problem's own linear system: H is assembled once per SQP iteration, the
 *      weighted constraint rows AᵀQ⁻¹A are its constraint term
 *      (LinearSystem::AssembleConstraintTerm) in every interior-point iteration, and H d
 *      comes from the assembled H. Linearized constraint rows are elastic
 *      (SequentialQuadraticMinimizerOptions::elastic_penalty), so the QP
 *      always has a solution; bounds are hard;
 *   3. takes the step, halved while it does not lower the l1 merit function
 *      f(x) + ν Σ violation (ν above the QP's multipliers);
 *   4. stops when feasible and stationary (a negligible QP step, or a
 *      negligible predicted decrease), or when it makes no progress.
 * Every decision is taken per subproblem on the device; a subproblem never
 * waits for another. Unlike the augmented Lagrangian, nothing grows a
 * penalty: the constraints hold to constraint_tolerance once the iteration
 * converges, in float32.
 *
 * Constraint batches are read only through EvaluateConstraint (their values
 * and Jacobians, numerically differentiated for kNumeric batches); their
 * penalties are not used. At the end of every call the multipliers of the
 * final QP are written to each batch's Multipliers() (one per row, natural
 * factor order, for the scaled rows s·c: μ >= 0 for inequalities, λ for
 * equalities). Constraint batches may not have a robust loss.
 */
class SequentialQuadraticMinimizer {
 public:
  /**
   * @throws std::invalid_argument for options out of range (constraint_tolerance,
   *         elastic_penalty, regularization not positive; max_elastic_penalty
   *         below elastic_penalty; qp_iterations or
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
  SequentialQuadraticMinimizerSummary Minimize(cudaStream_t stream, Problem &problem);

  /**
   * @brief Sets the problem's structure up without solving: the part of a
   * first Minimize() call that synchronizes (Hessian pattern, the solver's
   * analysis, constraint row maps, buffers). Optional; call it before
   * capturing Minimize() in a CUDA graph. Leaves the states unchanged.
   *
   * @throws std::invalid_argument as Minimize(), or if `stream` is being captured.
   */
  void Initialize(cudaStream_t stream, const Problem &problem);

  /**
   * @brief Device array of NumSubproblems() ints: the last Minimize() call's
   * outcome of each subproblem as a SequentialQuadraticMinimizerStatus value
   * (kMaxIterations for those still iterating as the budget ended, also in
   * real time). Written on the device, without a read-back.
   */
  const int *SubproblemStatus() const { return status_.data(); }

  /**
   * @brief Device array of NumSubproblems() floats: each subproblem's largest
   * scaled constraint violation at the last call's final states (0 without
   * constraint batches).
   */
  const float *SubproblemViolations() const { return violation_max_.data(); }

  /** @brief Subproblems of the last call (Problem::NumProblems()). */
  size_t NumSubproblems() const { return num_problems_; }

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
  dvector<float> trial_values_;       ///< Constraint values at a trial (rows' layout).
  dvector<int> row_active_;           ///< Per column: its subproblem is running.

  // Per subproblem.
  dvector<float> nu_;                                         ///< Merit weight ν.
  dvector<float> objective_, violation_sum_, violation_max_;  ///< At the iterate.
  dvector<float> previous_objective_;                         ///< Before the last step.
  dvector<float> previous_violation_;                         ///< Σ violation before it.
  dvector<float> penalty_;                                    ///< Elastic penalty M.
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
