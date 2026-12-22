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

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "cunls/common/pinned_vector.h"
#include "cunls/common/profiler.h"
#include "cunls/common/types.h"
#include "cunls/linear_solver/sparse_linear_solver.h"
#include "cunls/minimizer/linear_system/linear_system.h"
#include "cunls/minimizer/problem/jacobian_mode.h"
#include "cunls/minimizer/problem/minimizer_state.h"
#include "cunls/minimizer/problem/numeric_diff_jacobian.h"
#include "cunls/minimizer/problem/problem.h"
#include "cunls/minimizer/problem_partition.h"
#include "cunls/state/state_batch_ops.h"

namespace cunls {

/**
 * @brief Diagonal column scaling S for the normal equations.
 *
 * When not ``None``, the linear solve uses \f$S H S \, z = S b\f$ with
 * \f$b = -J^\top r\f$, then applies \f$\Delta x = S z\f$. ``None`` leaves
 * the standard system \f$H \Delta x = b\f$ unchanged.
 */
enum class ColumnScaling {
  /** No scaling (identity S). */
  None = 0,
  /**
   * \f$S_{ii} = 1 / \sqrt{H_{ii}}\f$ with a floor on the diagonal.
   *
   * Equivalently \f$1 / \|J_{:,j}\|_2\f$, since \f$H_{jj} = \|J_{:,j}\|_2^2\f$.
   */
  HessianDiagonal = 1,
};

/**
 * @brief Why Minimizer::Minimize() stopped iterating a (sub)problem.
 *
 * The values are ordered by severity: a summary over several subproblems
 * reports the highest value present (MinimizerSummary::termination_reason).
 */
enum class TerminationReason : int {
  /** Not determined: real-time (fixed-iteration) solves do not read it back. */
  NotDetermined = 0,
  /** Nothing to optimize: every state is constant. */
  NoFreeStates = 1,
  /** Converged: the cost fell below MinimizerOptions::cost_tolerance. */
  CostTolerance = 2,
  /** Converged: the squared step norm fell below MinimizerOptions::state_tolerance. */
  StateTolerance = 3,
  /**
   * Converged (Levenberg-Marquardt, SequentialQuadraticMinimizer at a feasible
   * point): the cost reduction the model predicts, relative to the cost, fell
   * below the method's relative_reduction_tolerance.
   */
  RelativeReductionTolerance = 4,
  /**
   * Converged (Gauss-Newton; SequentialQuadraticMinimizer at a feasible point;
   * the RANSAC refinement): a step did not lower the cost, so the method can
   * make no more progress. Normal at a minimum (float32 noise); with a high
   * final cost it points to a bad Jacobian or initial guess.
   */
  NoCostDecrease = 5,
  /** Not converged: MinimizerOptions::max_num_iterations was reached. */
  MaxIterations = 6,
  /**
   * Not converged: MinimizerOptions::max_consecutive_rejected_steps steps
   * were rejected in a row (Levenberg-Marquardt: at full damping).
   */
  MaxRejectedSteps = 7,
  /**
   * Not converged (AugmentedLagrangianMinimizer, SequentialQuadraticMinimizer):
   * the constraints are violated and the violation no longer decreases (the
   * augmented Lagrangian at its maximum penalty; SQP without progress while
   * infeasible). The constraints cannot be met together near this point.
   */
  Infeasible = 8,
  /**
   * Not converged: as MaxRejectedSteps, but the last trial step or its cost
   * was not finite (a failed linear solve, or a factor that returns NaN at
   * the trial states).
   */
  NonFiniteStep = 9,
  /** Not started, or stopped: a cost (or a constraint value) was NaN or infinite. */
  NonFiniteCost = 10,
};

/** @brief Number of TerminationReason values. */
constexpr int kNumTerminationReasons = 11;

/** @brief The enumerator's name, e.g. "MaxIterations". */
const char *ToString(TerminationReason reason);

/** @brief True for the reasons that count as converged (CostTolerance to NoCostDecrease). */
bool IsConvergence(TerminationReason reason);

/**
 * @brief Result of one Minimizer::Minimize() call, of every minimizer.
 *
 * Costs are totals over all subproblems (see Problem::SetProblemPartition);
 * with constraint batches they are the objective, the cost of the other
 * factors.
 */
struct MinimizerSummary {
  /**
   * @brief Iterations performed: Gauss-Newton / Levenberg-Marquardt
   * iterations (each builds and solves one linear system), the outer
   * iterations of AugmentedLagrangianMinimizer, the SQP iterations of
   * SequentialQuadraticMinimizer, the refinement iterations of RANSAC.
   */
  size_t num_iterations = 0;

  /**
   * @brief Iterations inside them, summed: the inner Levenberg-Marquardt
   * iterations of AugmentedLagrangianMinimizer, the interior-point
   * iterations of SequentialQuadraticMinimizer; 0 for the others.
   */
  size_t num_inner_iterations = 0;

  /** @brief Total cost of the states passed in. */
  float initial_cost = 0.0f;

  /** @brief Total cost of the states written back to the problem. */
  float final_cost = 0.0f;

  /**
   * @brief Total cost at the start of each iteration (Gauss-Newton,
   * Levenberg-Marquardt), the cost of each refinement iteration (RANSAC);
   * empty for the constrained minimizers.
   */
  std::vector<float> iteration_costs;

  /**
   * @brief Largest constraint violation over all rows and subproblems
   * (AugmentedLagrangianMinimizerOptions / SequentialQuadraticMinimizerOptions
   * ::constraint_tolerance measures it); 0 without constraint batches.
   */
  float max_violation = 0.f;

  /**
   * @brief Why the solve stopped. With several subproblems
   * (Problem::SetProblemPartition), the most severe reason any subproblem
   * stopped for (the highest TerminationReason value); the per-reason counts
   * are in num_problems_by_reason. NotDetermined in real time
   * (fixed iterations).
   */
  TerminationReason termination_reason = TerminationReason::NotDetermined;

  /**
   * @brief Number of subproblems that stopped for each reason, indexed by
   * TerminationReason (kNumTerminationReasons entries); empty when not
   * determined. Without a partition, a single 1 at termination_reason.
   */
  std::vector<size_t> num_problems_by_reason;

  /**
   * @brief One or two sentences for a person or an agent: why the solve
   * stopped and, when it did not converge, the likely causes and what to try.
   */
  std::string message;

  /** @brief Number of free (optimized) tangent-space parameters. */
  size_t num_free_parameters = 0;

  /** @brief Wall time of the Minimize() call in milliseconds. */
  double solve_time_ms = 0.0;

  /**
   * @brief True when every subproblem stopped at a convergence criterion
   * (IsConvergence()) or had nothing to optimize. False when the iteration
   * cap was hit, steps kept being rejected, or a cost was not finite.
   */
  bool Converged() const;

  /**
   * @brief Number of subproblems that stopped for `reason`
   * (num_problems_by_reason; 0 when not determined).
   */
  size_t NumProblems(TerminationReason reason) const;
};

/**
 * @brief Options of GaussNewtonMinimizer, and the base_options of
 * LevenbergMarquardtMinimizer, AugmentedLagrangianMinimizer and
 * SequentialQuadraticMinimizer (each documents the fields it reads).
 *
 * Convergence criteria, iteration limits, the linear solver, line search and
 * structure reuse. Every criterion is applied per subproblem (see
 * Problem::SetProblemPartition); a problem without a partition is one
 * subproblem.
 */
struct MinimizerOptions {
  /** @brief Maximum number of iterations of one Minimize() call. Default: 50 */
  size_t max_num_iterations = 50;

  /**
   * @brief Real-time mode: a fixed budget and no host synchronization.
   * Exactly max_num_iterations iterations, each with exactly
   * max_line_search_steps line-search evaluations; nothing is read back, so
   * the summary has num_iterations = max_num_iterations, NaN costs and
   * TerminationReason::NotDetermined (as SubproblemTerminationReasons()). The
   * structure setup synchronizes; with reuse_structure, calls on a structure
   * Initialize() (or an earlier call) set up can be captured in a CUDA graph (a
   * captured call that would synchronize throws std::invalid_argument
   * instead). Needs disable_safety_checks (the default): the safety checks
   * read solver failures back after every solve. In the base_options of
   * AugmentedLagrangianMinimizerOptions or SequentialQuadraticMinimizerOptions
   * it makes the whole constrained call real time (see each). Default: false
   */
  bool real_time = false;

  /**
   * @brief Convergence threshold for state updates.
   *
   * A subproblem has converged when its squared step norm falls below this
   * threshold.
   * Default: 1e-6
   */
  float state_tolerance = 1e-6f;

  /**
   * @brief Convergence threshold for the cost.
   *
   * A subproblem has converged when its cost falls below this threshold.
   * Default: 1e-6
   */
  float cost_tolerance = 1e-6f;

  /**
   * @brief Maximum number of consecutive rejected steps before declaring
   *        convergence.
   *
   * When a subproblem rejects this many steps in a row (every trial step is
   * not good enough by the minimizer's rule), it is treated as converged
   * because it can no longer make progress. Levenberg-Marquardt adds the
   * rejections its damping needs to escalate from lambda_min to lambda_max,
   * so the cap counts the rejections at full damping. Set to 0 to disable this
   * criterion.
   * Default: 5
   */
  size_t max_consecutive_rejected_steps = 5;

  /**
   * @brief Type of sparse linear solver to use.
   *
   * Supported options:
   *  - BlockSparseCholesky (default): supernodal sparse Cholesky on the GPU
   *    (no external dependencies); exact steps. The fastest choice for pose
   *    graphs, bundle adjustment and visual-inertial problems, whose graphs
   *    have local structure (small separators). Requires an SPD system:
   *    Gauss-Newton needs every gauge fixed (Levenberg-Marquardt damps it).
   *  - BlockSparsePCG: block-Jacobi preconditioned CG; derives the
   *    per-state-batch block layout automatically. Inexact steps (stops at
   *    a relative residual). Preferred when the graph has no small
   *    separators, so that a direct factor fills in (many long-range
   *    random edges), and for very large well-conditioned systems of small
   *    blocks, where a few CG iterations beat a factorization.
   *  - cuDSS: NVIDIA cuDSS sparse direct solver (optional dependency).
   *  - DenseLDLT: converts CSR to dense, solves with a custom pivoted
   *    LDLT kernel.  Suitable for small dense Hessians.
   *  - DenseCholesky / DenseQR: cuSOLVER-backed dense solves.
   *  - BlockTridiagonal: block-tridiagonal Cholesky for stage-ordered
   *    problems (Problem::SetStateStages).
   *
   * Not used with LinearSystemType::SchurComplement (always
   * BlockSparseCholesky).
   *
   * Default: BlockSparseCholesky.
   */
  SparseLinearSolverType sparse_linear_solver_type = SparseLinearSolverType::BlockSparseCholesky;

  /**
   * @brief Configuration for the sparse linear solver.
   *
   * Contains backend-specific options.  Only the field corresponding to
   * @ref sparse_linear_solver_type is read:
   *  - `block_sparse_pcg_options` for `BlockSparsePCG` (its block layout is
   *    derived from the problem's state batches when the structure is set up),
   *  - `cudss_solver_options` for `cuDSS`,
   *  - `BlockSparseCholesky`, `BlockTridiagonal` and the dense backends have no
   *    extra options.
   *
   * To enable multi-threaded cuDSS, set
   * `cudss_solver_options.threading_lib_path` to the full path of
   * `libcudss_mtlayer_gomp.so` (or equivalent).
   */
  SparseLinearSolverConfig sparse_linear_solver_config = {};

  /**
   * @brief How each iteration's linear system is formed; see LinearSystemType.
   * Default: Assembled.
   */
  LinearSystemType linear_system = LinearSystemType::Assembled;

  /**
   * @brief Optional diagonal scaling of the normal equations.
   *
   * See ColumnScaling. Default: None.
   */
  ColumnScaling column_scaling = ColumnScaling::None;

  /**
   * @brief Disable runtime safety checks inside the minimizer.
   *
   * When false, the minimizer enables all optional runtime validation
   * that can catch numerical problems early.  Currently this covers
   * post-factorization checks in the linear solver:
   *  - BlockSparseCholesky: the read-back of the pivot-failure flag (a
   *    clearly negative or non-finite pivot).
   *  - SchurComplement: the read-back of the landmark-block failure flag (a
   *    landmark block that cannot be factored even with a diagonal shift).
   *  - Cholesky: cuSOLVER devInfo after potrf and potrs (non-SPD or
   *    invalid-parameter detection).
   *  - QR: diagonal-of-R inspection for rank deficiency.
   *  - LDLT: in-kernel pivot and diagonal checks during factorization
   *    and solve.
   *
   * On failure the solver's Solve() returns false and a diagnostic is
   * emitted via LogError().  Levenberg-Marquardt treats a false return as
   * a rejected step and raises its damping; Gauss-Newton throws
   * std::runtime_error (see
   * internal::UnconstrainedMinimizer::RejectsFailedSolves()).
   *
   * When true, every check listed above is skipped: no device-to-host
   * memcpy, no stream synchronization, and no in-kernel validation.
   * This can noticeably reduce per-iteration latency for small systems
   * but may produce silently incorrect results if the matrix is singular
   * or ill-conditioned.
   *
   * Default: true (safety checks disabled).
   */
  bool disable_safety_checks = true;

  /**
   * @brief Global default Jacobian strategy for every residual batch.
   *
   * `kAnalytic` (default) uses each FactorBatch's own hand-derived Jacobian.
   * `kNumeric` derives Jacobians via finite differences instead (see
   * `NumericDiffJacobianBuilder`), requiring only residual-only evaluation
   * support from the factor batch. Individual residual batches can override
   * this default via `Problem::AddFactorBatch`'s `jacobian_mode_override`
   * parameter.
   */
  JacobianMode jacobian_mode = JacobianMode::kAnalytic;

  /**
   * @brief Backtracking line search: when a step does not decrease the cost,
   * it is halved along the same direction up to this many times, and the first
   * shorter step that decreases the cost is taken. Any step that decreases the
   * cost is then taken, also one the step-quality rule would reject
   * (Levenberg-Marquardt keeps its damping: the step length is the line
   * search's job). Useful when the cost has kinks or curvature the
   * Gauss-Newton model does not see, such as the inequality rows and curved
   * constraints of constraint batches. 0 disables it. Default: 0
   */
  size_t max_line_search_steps = 0;

  /**
   * @brief The problem's structure is unchanged since this minimizer's
   * previous Minimize() or Initialize() call on it: same batches, connectivity
   * (also the contents of device index tables), active and constant counts,
   * constant ids and subproblem partition; only state values, factor data and
   * state bounds may differ. Later calls then skip the structure setup (index
   * expansion, Hessian pattern, symbolic analysis of the linear solver,
   * subproblem maps). A cheap host-side check of the sizes falls back to the
   * full setup when they differ; changes it cannot see (rewritten index
   * tables or constant ids at the same sizes) must not be combined with this
   * option. Typical use: a real-time loop that re-solves the same problem
   * with new measurements. Default: false
   */
  bool reuse_structure = false;

  /**
   * @brief Tuning for numeric-diff Jacobians. Ignored when `jacobian_mode`
   * (and every per-group override) is `kAnalytic`.
   */
  NumericDiffOptions numeric_diff_options = {};
};

/**
 * @brief The interface of every minimizer: GaussNewtonMinimizer,
 * LevenbergMarquardtMinimizer, AugmentedLagrangianMinimizer,
 * SequentialQuadraticMinimizer and the RANSAC minimizers.
 *
 * A minimizer is constructed with its options (fixed for its lifetime) and
 * bound to no problem; all but RANSAC cache the structure of the last problem
 * they solved (see MinimizerOptions::reuse_structure). Use a `Minimizer &` to
 * accept any of them.
 */
class Minimizer {
 public:
  virtual ~Minimizer() = default;
  Minimizer(const Minimizer &) = delete;
  Minimizer &operator=(const Minimizer &) = delete;
  Minimizer(Minimizer &&) = delete;
  Minimizer &operator=(Minimizer &&) = delete;

  /**
   * @brief Minimizes the problem from its current states; on return the
   * states hold the result (also when it did not converge).
   *
   * Enqueues work on `stream` and synchronizes it before returning, except a
   * real-time call (MinimizerOptions::real_time), which returns a summary
   * with NaN costs and reads at most the subproblems' outcomes back (see each
   * class).
   *
   * @param stream CUDA stream for all device work.
   * @param problem Problem to solve; its states are updated in place.
   * @return Iterations, costs, the outcome (termination_reason,
   *         num_problems_by_reason, message) and the wall time.
   * @throws std::invalid_argument for a problem the method does not solve
   *         (see each class), invalid sizes or partition (Problem::CheckSizes),
   *         or a call that would synchronize while `stream` is being captured
   *         into a CUDA graph (thrown before any work is enqueued).
   */
  virtual MinimizerSummary Minimize(cudaStream_t stream, Problem &problem) = 0;

  /**
   * @brief Sets the problem's structure up without solving: the part of a
   * first Minimize() call that synchronizes. Optional: Minimize() does it
   * itself when needed. Call it before capturing Minimize() in a CUDA graph
   * (real_time and reuse_structure set), or to keep the setup out of the
   * first solve. Leaves the states unchanged and synchronizes `stream`.
   *
   * @throws std::invalid_argument if `stream` is being captured, or the
   *         problem is invalid for the method.
   */
  virtual void Initialize(cudaStream_t stream, const Problem &problem) = 0;

  /**
   * @brief Device array of NumSubproblems() ints: the TerminationReason value
   * of each subproblem in the last Minimize() call (NotDetermined where a
   * real-time call did not determine it). Valid until the next call. Use it to
   * find which of many independent subproblems did not converge.
   */
  virtual const int *SubproblemTerminationReasons() const = 0;

  /** @brief Subproblems of the last Minimize() call (Problem::NumProblems()). */
  virtual size_t NumSubproblems() const = 0;

 protected:
  Minimizer() = default;
};

namespace internal {

class UnconstrainedMinimizer;

/**
 * @brief Removes unknowns from a linear system (InnerSolve::restrict_system):
 * declares the mask that holds them (SystemModifications::mask) and zeroes
 * their right-hand side entries. Called with `step` null before a solve; after
 * a solve with the solved `step`, returning true asks for another solve.
 */
using SystemRestriction = std::function<bool(cudaStream_t stream, const MinimizerState &state,
                                             SystemModifications &modifications,
                                             dvector<float> &rhs, const dvector<float> *step)>;

/**
 * @brief Settings of one inner solve of AugmentedLagrangianMinimizer (internal).
 *
 * Minimizer::Minimize() runs with the values of MinimizerOptions and no
 * device arrays.
 */
struct InnerSolve {
  /// Iteration cap of the call.
  size_t max_num_iterations = 0;
  /// Line-search steps of the call (see MinimizerOptions::max_line_search_steps).
  size_t max_line_search_steps = 0;
  /// See MinimizerOptions::reuse_structure.
  bool reuse_structure = false;
  /// Real time: exactly max_num_iterations iterations, each with exactly
  /// max_line_search_steps line-search evaluations, and no host
  /// synchronization. The returned summary has the cap as its iteration count
  /// and NaN costs.
  bool fixed_iterations = false;
  /// The caller manages the problem's constraints: constraint batches
  /// evaluate augmented-Lagrangian rows with its multipliers and penalties,
  /// and box-bounded states are kept in their bounds by its restrict_system
  /// (otherwise a problem with either is rejected).
  bool constraints_managed = false;
  /// Removes unknowns from the linear system: declares the mask that holds
  /// them (SystemModifications::mask) and zeroes their right-hand side entries,
  /// so their step is exactly 0. Called every iteration once the system is built (and
  /// updated by the subclass) with `step` null, before the solve; then after
  /// each solve with the solved `step`: returning true asks for another solve
  /// (it removed more unknowns), false keeps the step. `state` holds the
  /// current states. Empty: nothing is removed.
  SystemRestriction restrict_system;
  /// Device array of Problem::NumProblems() ints, written: nonzero where a
  /// subproblem stopped at an iteration cap (max_num_iterations, or its own
  /// problem_iteration_cap) instead of converging.
  int *problem_at_cap = nullptr;
  /// Device array of Problem::NumProblems() ints, read: subproblems with a
  /// positive entry are not iterated (keep their states); zero and negative
  /// entries iterate.
  const int *problem_frozen = nullptr;
  /// Device array of Problem::NumProblems() ints, read, or nullptr: the
  /// iteration cap of each subproblem in this call (at most
  /// max_num_iterations). A subproblem that reaches its cap stops
  /// (MaxIterations, reported in problem_at_cap) while the others continue,
  /// so subproblems in different phases share one call. Not with
  /// fixed_iterations.
  const int *problem_iteration_cap = nullptr;
};

/** @brief Minimize() with the settings of `inner` (AugmentedLagrangianMinimizer, tests). */
MinimizerSummary InnerMinimize(UnconstrainedMinimizer &minimizer, cudaStream_t stream,
                               Problem &problem, const InnerSolve &inner);

/**
 * @brief A minimizer's linear system built at the solution of its last solve
 * (internal): what SolutionGradient differentiates. Pointers into the
 * minimizer, valid until its next call.
 */
struct SolutionLinearization {
  /// No free states: nothing to differentiate (the other fields are unset).
  bool no_free_states = false;
  /// MinimizerOptions::real_time: nothing may be read back.
  bool real_time = false;
  /// H at the solution (assembled, not factored).
  LinearSystem *system = nullptr;
  /// Its modifications: the column scale and the caller's mask (no damping).
  SystemModifications *modifications = nullptr;
  /// Scratch of the system's size (a right-hand side), overwritten.
  dvector<float> *rhs = nullptr;
  /// Scratch of the system's size (a solution), overwritten.
  dvector<float> *step = nullptr;
  /// The system's per-factor Jacobian blocks (loss-corrected), residual batches concatenated,
  /// each in the order of JacobianLayout::evaluation_order.
  const float *jacobians = nullptr;
  /// The solution: the minimizer's copies of the states (their state pointers address them).
  const MinimizerState *state = nullptr;
  /// The subproblems of the system's rows.
  ProblemPartition *partition = nullptr;
  /// [p]: the TerminationReason of the last solve (the outer one of the augmented Lagrangian).
  const int *termination = nullptr;
};

/**
 * @brief Rebuilds `minimizer`'s linear system at the solution of its last
 * Minimize(problem) (the problem's states) and applies `restriction` (empty:
 * none) with the steepest-descent right-hand side, as an iteration would.
 *
 * @throws std::invalid_argument if the problem is not the one the minimizer
 *         solved last (or its sizes changed), or `stream` is being captured
 *         and the minimizer is not real time.
 */
SolutionLinearization LinearizeAtSolution(UnconstrainedMinimizer &minimizer, cudaStream_t stream,
                                          const Problem &problem,
                                          const SystemRestriction &restriction);

/**
 * @brief Whether `stream` is being captured into a CUDA graph (also an
 * invalidated capture that has not ended yet). The minimizers check it before
 * any work, and throw instead of running a call that would synchronize.
 */
bool StreamIsCapturing(cudaStream_t stream);

/**
 * @brief Checks a Minimize() call before any work: when `stream` is being
 * captured into a CUDA graph, throws std::invalid_argument (named after
 * `caller`) if the call would synchronize: a converging solve (`real_time`
 * false), solver safety checks on (`safety_checks`; they read failures back
 * after every solve) or a structure that is not set up yet (`set_up` false).
 * Shared by every minimizer, so all reject the same captures with the same fix.
 * @return Whether the stream is being captured (the call passed the checks).
 */
bool CheckCapture(cudaStream_t stream, const std::string &caller, bool real_time,
                  bool safety_checks, bool set_up);

/**
 * @brief The problem Minimizer::Initialize() set up last (null while none is, or
 * while a setup is under way); calls with reuse_structure skip the setup.
 */
struct MinimizerStructure {
  const Problem *problem = nullptr;  ///< Problem of the last complete setup.
  std::vector<size_t> signature;     ///< Its size signature.
};

/** @brief The linearized problem and its solution. */
struct MinimizerSystem {
  std::unique_ptr<LinearSystem> linear_system;  ///< H = JᵀJ, its modifications and solver.
  NumericDiffJacobianBuilder numeric_diff;      ///< Jacobians of kNumeric residual batches.
  dvector<float> residuals;                     ///< Residuals of every active factor.
  PerFactorJacobians factor_jacobians;          ///< Dense Jacobian block of every factor.
  dvector<float> rhs;                           ///< -Jᵀr (scaled and masked like the system).
  dvector<float> column_scale;                  ///< S of ColumnScaling::HessianDiagonal.
  dvector<float> step;                          ///< The step δ, one entry per free column.
  /// Per free column: nonzero while its subproblem iterates (partitioned
  /// problems; SystemModifications::row_active).
  dvector<int> row_active;
  /// What the next solve changes in H: the column scale (BuildSystem()), the
  /// subclass's damping (UpdateSystem), the caller's mask (restrict_system)
  /// and the active rows; LinearSystem::Factorize() reads it.
  SystemModifications modifications;
};

/** @brief Scratch buffers and read-back slots. */
struct MinimizerScratch {
  dvector<float> buffer;                 ///< Per-factor costs, residuals and workspaces.
  dvector<float> d_scalars;              ///< Device scalars: totals and read-back slots.
  PinnedVector<float> h_scalars;         ///< Host mirror of d_scalars.
  dvector<float> d_partials;             ///< Reduction partials.
  dvector<float *> item_state_pointers;  ///< State pointers in JacobianLayout::evaluation_order.
  dvector<unsigned int> d_termination_counts;       ///< Subproblems per TerminationReason.
  PinnedVector<unsigned int> h_termination_counts;  ///< Host mirror of d_termination_counts.
};

/**
 * @brief Structure setup of Minimize() for `problem`: checks the sizes,
 * expands the index tables, re-plans numeric-diff batches, sizes the
 * residuals and Jacobians, lays out the tangent space (`state_ops`) and builds
 * the Hessian pattern. Internal; tests use it to assemble systems in isolation.
 */
void SetUpStructure(cudaStream_t stream, const Problem &problem, const MinimizerOptions &options,
                    StateBatchOps &state_ops, MinimizerSystem &system);

/**
 * @brief The linear system MinimizerOptions::linear_system selects: the
 * assembled normal equations with the solver of
 * MinimizerOptions::sparse_linear_solver_type, or the Schur complement with
 * BlockSparseCholesky (sparse_linear_solver_type ignored, with a warning when
 * set to another solver).
 *
 * @throws std::invalid_argument for an unknown LinearSystemType.
 */
std::unique_ptr<LinearSystem> CreateLinearSystem(const MinimizerOptions &options);

/**
 * @brief Step 1 of Minimize(): the Gauss-Newton system at `state`, H = JᵀJ and
 * rhs = -Jᵀr, then S H S z = S b with column scaling. Requires SetUpStructure
 * for the same problem. Internal; tests use it to assemble systems in
 * isolation.
 *
 * @param batches Residual batches to evaluate and assemble (`(*batches)[i]`
 *        for batch i), or nullptr for all. The others are not evaluated (their
 *        residual and Jacobian slots keep their contents) and contribute
 *        nothing: SequentialQuadraticMinimizer builds its objective without
 *        its constraint batches, which it evaluates itself.
 */
void BuildSystem(cudaStream_t stream, const Problem &problem, const MinimizerState &state,
                 const MinimizerOptions &options, MinimizerSystem &system,
                 MinimizerScratch &scratch, const std::vector<bool> *batches = nullptr);

/** @brief updated = current ⊞ step, on each state's manifold. */
void UpdateStates(cudaStream_t stream, StateBatchOps &state_ops, const MinimizerState &current,
                  const dvector<float> &step, MinimizerState &updated);

/**
 * @brief Host-side signature of the problem's structure, compared by
 * MinimizerOptions::reuse_structure: the subproblem count, every state batch
 * with its active and constant counts and bounded components, and every
 * residual batch with its active count and number of state pointers.
 */
std::vector<size_t> StructureSignature(const Problem &problem);

/**
 * @brief The number of subproblems per TerminationReason in `reasons` (one int
 * per subproblem, `n` of them) into `d_counts` (kNumTerminationReasons
 * unsigned ints on the device, zeroed here). Asynchronous: the minimizers
 * read the counts back with their final synchronization.
 */
void CountTerminationReasons(cudaStream_t stream, const int *reasons, size_t n,
                             unsigned int *d_counts);

/**
 * @brief summary.num_problems_by_reason from the host copy of the counts of
 * CountTerminationReasons(), and summary.termination_reason, the most severe
 * reason present.
 */
void SetTermination(const unsigned int *counts, MinimizerSummary &summary);

/**
 * @brief The Gauss-Newton loop shared by GaussNewtonMinimizer and
 * LevenbergMarquardtMinimizer (internal: construct one of them).
 *
 * Minimizes the problem's total cost, ½ Σ ρ(‖r‖²), by repeating:
 *   1. build the linear system H δ = -g at the current states (LinearSystem;
 *      with column scaling),
 *   2. let the subclass update them (UpdateSystem),
 *   3. solve for the step δ,
 *   4. evaluate the cost at the trial states, shortening δ by line search
 *      if enabled (MinimizerOptions::max_line_search_steps),
 *   5. let the subclass classify each step (ClassifySteps),
 *   6. take or reject each step, and stop each subproblem that converged or
 *      hit the rejection cap (MinimizerOptions::max_consecutive_rejected_steps).
 *
 * When the only subproblem rejects its step, the states are unchanged and
 * the linearization is kept: the next iteration redoes step 2 only (new
 * damping), unless InnerSolve::restrict_system is set. With
 * RejectsFailedSolves() a failed solve in step 3 counts as a rejected step.
 *
 * A problem made of independent subproblems (Problem::SetProblemPartition)
 * is solved in one linear system, but every decision in steps 4 to 6 is
 * taken per subproblem. A problem without a partition is one subproblem.
 * Each iteration makes one small read-back to the host (total cost and number
 * of running subproblems), plus one per line-search step.
 *
 * The problems it solves have no constraint batches and no box-bounded
 * states (AugmentedLagrangianMinimizer and SequentialQuadraticMinimizer solve
 * those; the augmented Lagrangian runs this loop for its inner solves).
 */
class UnconstrainedMinimizer : public Minimizer {
 public:
  /**
   * @brief Minimizes the problem's cost, starting from its current states.
   *
   * On return the problem's states hold the result (also when the iteration
   * limit was hit).
   * Enqueues work on `stream` and synchronizes it before returning.
   *
   * @param stream CUDA stream for all device work.
   * @param problem Problem to solve; its states are updated in place.
   * @return Iteration count, costs, why it stopped (termination_reason,
   *         message) and the wall time.
   * @throws std::invalid_argument if the problem has constraint factor
   *         batches or box-bounded states (solve those with
   *         SequentialQuadraticMinimizer or AugmentedLagrangianMinimizer), or its
   *         sizes, connectivity or partition are invalid (see
   *         Problem::CheckSizes), or if `stream` is being captured into a
   *         CUDA graph and the call would synchronize: a converging solve
   *         (MinimizerOptions::real_time off), or a call that sets up the
   *         structure (a first call on the problem that Initialize() did not
   *         set up, or any call without reuse_structure). It throws before
   *         enqueuing any work, so the capture stays valid.
   * @throws std::runtime_error if the linear solver fails and the method
   *         cannot recover from it (see RejectsFailedSolves()).
   */
  MinimizerSummary Minimize(cudaStream_t stream, Problem &problem) override;

  /**
   * @brief Sets the problem's structure up without solving: the work a
   * Minimize() call does first when the structure is not set up (index
   * expansion, Hessian pattern, subproblem maps, the linear solver's
   * analysis), and the only part of it that synchronizes. Optional:
   * Minimize() calls it itself on a first call, on a changed structure and on
   * every call without MinimizerOptions::reuse_structure. Call it before
   * capturing Minimize() in a CUDA graph (real_time and reuse_structure set),
   * or to keep the setup out of the first solve.
   *
   * Assembles the system once at the current states (some solvers' analysis
   * reads its values) and leaves the states unchanged. Accepts constraint
   * batches and box-bounded states (AugmentedLagrangianMinimizer sets its inner
   * solver up with it); Minimize() rejects those. Enqueues work on `stream`
   * and synchronizes it before returning.
   *
   * @param stream CUDA stream for all device work; not one being captured.
   * @param problem Problem the following Minimize() calls solve.
   * @throws std::invalid_argument if `stream` is being captured into a CUDA
   *         graph, or the problem's sizes or device are invalid.
   * @throws std::runtime_error if the linear solver rejects the system.
   */
  void Initialize(cudaStream_t stream, const Problem &problem) override;

  /** @copydoc Minimizer::SubproblemTerminationReasons */
  const int *SubproblemTerminationReasons() const override { return partition_.Termination(); }

  /** @copydoc Minimizer::NumSubproblems */
  size_t NumSubproblems() const override { return partition_.NumProblems(); }

 protected:
  /**
   * @brief For subclasses: stores the options and creates the linear system.
   * @param name The subclass's name, e.g. "GaussNewtonMinimizer" (errors name it).
   * @param options Options common to all minimizers.
   */
  UnconstrainedMinimizer(std::string name, const MinimizerOptions &options);

  /**
   * @brief Options the loop runs with (for Levenberg-Marquardt the base
   * options, with max_consecutive_rejected_steps widened by the damping's
   * escalation room).
   */
  const MinimizerOptions &Options() const { return options_; }

 private:
  /**
   * @brief Subclass step 2: modifies the linear system before the solve.
   *
   * Called once per iteration, after the Gauss-Newton system for the current
   * states has been assembled into `system`. Gauss-Newton leaves it as is;
   * Levenberg-Marquardt declares its damping (SystemModifications::damping).
   *
   * @param stream CUDA stream; enqueue only, do not synchronize.
   * @param iteration 0 on the first iteration of this Minimize() call.
   * @param system The assembled linear system (H and its diagonal); read only.
   * @param modifications The modifications of the coming solve: its column
   *        scale is set; the subclass may set the damping.
   * @param partition Subproblems, with the outcome of the previous
   *        iteration's steps (ProblemPartition::Outcome); read only.
   */
  virtual void UpdateSystem(cudaStream_t stream, size_t iteration, const LinearSystem &system,
                            SystemModifications &modifications,
                            const ProblemPartition &partition) = 0;

  /**
   * @brief Subclass step 5: classifies each subproblem's trial step.
   *
   * Called once per iteration, after the trial cost of every subproblem is
   * known. For each active subproblem p, writes two flags:
   *   - ProblemPartition::Reject()[p]: the step is not good enough by this
   *     method's rule;
   *   - ProblemPartition::Converged()[p]: 0, or the TerminationReason value
   *     of the convergence test the subproblem meets (CostTolerance to
   *     NoCostDecrease).
   * Only classifies; the base then decides. A rejected step is still taken
   * if the line search shortened it to a lower cost; a converged subproblem
   * stops, keeping its step only if the cost did not increase; a step to a
   * non-finite cost is always rejected.
   *
   * @param stream CUDA stream; enqueue only, do not synchronize.
   * @param system The linear system the step was solved from.
   * @param step The (possibly shortened) step δ, one entry per free column.
   * @param partition Subproblems with current cost (Cost), trial cost
   *        (NewCost) and ‖δ‖² (StepSquared); write Reject() and Converged()
   *        only.
   */
  virtual void ClassifySteps(cudaStream_t stream, const LinearSystem &system,
                             const dvector<float> &step, ProblemPartition &partition) = 0;

  /**
   * @brief Whether a failed linear solve (LinearSystem::Solve() returning
   * false, e.g. a factorization that found the system not positive definite)
   * counts as a rejected step, which this method answers with more damping.
   * Otherwise Minimize() throws std::runtime_error. Default: false.
   */
  virtual bool RejectsFailedSolves() const { return false; }

  friend MinimizerSummary InnerMinimize(UnconstrainedMinimizer &minimizer, cudaStream_t stream,
                                        Problem &problem, const internal::InnerSolve &inner);
  friend SolutionLinearization LinearizeAtSolution(UnconstrainedMinimizer &minimizer,
                                                   cudaStream_t stream, const Problem &problem,
                                                   const SystemRestriction &restriction);

  // Implementation state; the behaviour lives in minimizer.cu.
  const std::string name_;  ///< The subclass's name, for errors.
  const MinimizerOptions options_;
  internal::MinimizerStructure structure_;  ///< Cached setup of the last problem.
  internal::MinimizerSystem system_;        ///< Linearization, linear system, step.
  internal::MinimizerScratch scratch_;      ///< Buffers and read-back slots.
  StateBatchOps state_ops_;                 ///< Manifold plus and tangent layout.
  ProblemPartition partition_;              ///< Subproblems and their step bookkeeping.
  MinimizerState current_state_;            ///< States before the step.
  MinimizerState updated_state_;            ///< States at the trial point.
  int device_ = -1;  ///< Device of the buffers above (that of the first problem solved).
  profiler::Domain profiler_domain_{"Minimizer"};
};

}  // namespace internal
}  // namespace cunls
