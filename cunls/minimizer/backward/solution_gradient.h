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
#include <functional>
#include <string>
#include <vector>

#include "cunls/common/pinned_vector.h"
#include "cunls/common/types.h"
#include "cunls/minimizer/minimizer.h"

namespace cunls {

/**
 * @brief Per-subproblem outcome of SolutionGradient::Backward, ordered by severity:
 * BackwardSummary::status is the largest value over the subproblems.
 */
enum class BackwardStatus : int {
  /**
   * Not checked: real-time (fixed-iteration) solves do not determine whether
   * they converged, and their backward pass reads nothing back.
   */
  kNotDetermined = 0,
  /** Gradient at the solution of a converged solve. */
  kOk = 1,
  /** Nothing to differentiate (every state constant); the gradients are zero. */
  kNoFreeStates = 2,
  /**
   * The forward solve stopped without converging (iteration cap, rejected
   * steps, constraints not met): the gradient is that of the linearization at the final states,
   * which are not a stationary point. Fix: raise max_num_iterations or loosen
   * the tolerances.
   */
  kNotConverged = 3,
  /**
   * H at the solution could not be factored, or gave a non-finite solution
   * (a gauge freedom no constant state fixes, a state no factor constrains);
   * the subproblem's gradients are zero. Fix: hold a state constant, add a
   * prior, or set SolutionGradientOptions::damping > 0.
   */
  kSingularSystem = 4,
};

/** @brief Number of BackwardStatus values. */
constexpr int kNumBackwardStatuses = 5;

/** @brief Name of a BackwardStatus ("Ok", "NotConverged", ...). */
const char *ToString(BackwardStatus status);

/** @brief Result of SolutionGradient::Backward. */
struct BackwardSummary {
  /** Most severe status over the subproblems (kNotDetermined in real time: no read-back). */
  BackwardStatus status = BackwardStatus::kNotDetermined;
  /** Subproblems per BackwardStatus (empty in real time). */
  std::vector<size_t> num_problems_by_status;
  /** What happened, with the fix when a subproblem is not kOk. */
  std::string message;
  /** Host wall time of the call [ms]. */
  double time_ms = 0.0;
};

/** @brief Options of SolutionGradient. */
struct SolutionGradientOptions {
  /**
   * μ of the backward system (H + μ diag H) λ = x̄ (in the minimizer's column
   * scaling, if any). 0 (default) gives the exact implicit gradient; a small
   * positive value gives a gradient for problems whose H is singular at the
   * solution (a gauge freedom no constant state fixes), at the cost of a bias.
   */
  float damping = 0.0f;
};

/**
 * @brief The gradient of a loss on a minimizer's solution with respect to the
 * problem's inputs, by implicit differentiation.
 *
 * A solve is a function x* = solve(θ) of everything its residuals read
 * besides the free states: factor data (measurements, targets, weights) and
 * the values of constant states. At x* the cost's gradient vanishes, so
 * d(x*)/dθ = -H⁻¹ ∂²F/∂x∂θ with the Gauss-Newton H = JᵀJ of the solve. For a
 * loss L(x*) with cotangent x̄ = dL/dx*, Backward() solves (H + μ diag H) λ = x̄
 * once with the minimizer's own linear system and writes λ per state batch
 * (Adjoints()), per factor the cotangent of its raw residuals r̄ = -J λ
 * (ResidualCotangents()), and the gradients of the constant states
 * (ConstantStateGradients(), Σ Jᵀ r̄). The gradient of any input z of a
 * factor is (∂r/∂z)ᵀ r̄ plus the part through the Jacobians,
 * -Σ rᵀ ∂(J λ)/∂z (zero at zero residual and for inputs the Jacobians do not
 * read), which needs λ. The initial values of free states have no gradient
 * (the solution does not depend on them locally), nor does the structure.
 *
 * H is the Gauss-Newton matrix of the solve: with μ = 0 the gradient is exact
 * for linear least squares and at zero residual, and otherwise drops the
 * second-order residual terms Σ rᵢ ∇²rᵢ of the true Hessian (a bias proportional to the
 * residual at the solution). Robust losses: the robust weights are frozen at
 * the solution in H (the solve drops a loss's negative curvature, as Ceres
 * does). With an AugmentedLagrangianMinimizer, components held at an active
 * bound have zero sensitivity and constraint batches are differentiated
 * through their augmented-Lagrangian rows (the KKT sensitivity up to
 * O(1/ρ)); their r̄ is that of the constraint values.
 *
 * Usage, after `minimizer.Minimize(stream, problem)`:
 * @code
 *   SolutionGradient gradient(minimizer);
 *   gradient.Initialize(stream, problem);             // once per structure
 *   // write dL/dx* into gradient.SolutionCotangents(k), then
 *   gradient.Backward(stream, problem);
 *   // read gradient.Adjoints(k), ResidualCotangents(i), ConstantStateGradients(k)
 * @endcode
 * Initialize() sizes every buffer: Backward() allocates nothing and, with
 * MinimizerOptions::real_time, reads nothing back, so it can be captured into
 * a CUDA graph. The minimizer must outlive this object; the minimizer is not
 * changed beyond its linear system (rebuilt at the next Minimize()).
 */
class SolutionGradient {
 public:
  /**
   * @brief The gradient of `minimizer`'s solutions: a GaussNewtonMinimizer,
   * LevenbergMarquardtMinimizer or AugmentedLagrangianMinimizer (bounds and
   * constraints, see above).
   *
   * @throws std::invalid_argument for another minimizer (SequentialQuadraticMinimizer,
   *         the RANSAC minimizers).
   */
  explicit SolutionGradient(Minimizer &minimizer, const SolutionGradientOptions &options = {});

  /**
   * @brief Sets up for `problem` (the problem the minimizer solves): lays its
   * free columns out and sizes every buffer; SolutionCotangents() start at
   * zero. Call again when the problem's structure changes. Allocates and
   * synchronizes `stream`.
   *
   * @throws std::invalid_argument if the problem has more state batches, or a
   *         factor more state slots, than the backward kernels support.
   */
  void Initialize(cudaStream_t stream, const Problem &problem);

  /**
   * @brief x̄ = dL/dx* for the next Backward() of state batch `k` (problem
   * order): a device array of NumActiveStates() x TangentSize() floats, one
   * row per state in tangent coordinates (the state's Plus convention, e.g.
   * [ω, v] for SE(3)). Rows of constant states are ignored. Written by the
   * caller; Backward() only reads it.
   */
  float *SolutionCotangents(size_t k);

  /**
   * @brief The gradients of the last Minimize(problem)'s solution: reads
   * SolutionCotangents() and writes Adjoints(), ResidualCotangents() and
   * ConstantStateGradients(). Re-linearizes at the solution (the problem's
   * states) and runs one factorization and one solve.
   *
   * When every state is constant there is nothing to solve: the outputs are zero.
   *
   * @return Status per subproblem (counts, the most severe, message with the
   *         fix); with MinimizerOptions::real_time nothing is read back
   *         (status kNotDetermined, no counts; SubproblemStatuses() has the
   *         singular subproblems on the device).
   * @throws std::invalid_argument if `problem` is not the one of Initialize()
   *         and of the minimizer's last solve, or its sizes (states, constant
   *         states, factors) changed since Initialize(), or the stream is being
   *         captured and the call would read back.
   */
  BackwardSummary Backward(cudaStream_t stream, const Problem &problem);

  /**
   * @brief After Backward(): r̄ = dL/dr of residual batch `i` (problem
   * order), NumActiveFactors() x ResidualsSize() floats in natural factor
   * order: the cotangent of the factors' raw residuals (before the robust
   * loss; for a constraint batch, of its constraint values).
   */
  const float *ResidualCotangents(size_t i) const;

  /**
   * @brief After Backward(): dL/d(state) of state batch `k`'s constant states,
   * NumActiveStates() x TangentSize() floats (rows of free states are 0).
   */
  const float *ConstantStateGradients(size_t k) const;

  /**
   * @brief After Backward(): λ = (H + μ diag H)⁻¹ x̄ of state batch `k`,
   * NumActiveStates() x TangentSize() floats (rows of constant states are 0):
   * the direction in which an input changes the loss through the solution,
   * dL/dθ = -λᵀ ∂(∇F)/∂θ for any input θ, with ∇F = Σ Jᵀr the cost gradient.
   * Valid until the next Backward().
   */
  const float *Adjoints(size_t k) const;

  /**
   * @brief After Backward(): the BackwardStatus of every subproblem, a device
   * array of Problem::NumProblems() ints (also in real time, where converged
   * and unconverged subproblems are both kNotDetermined).
   */
  const int *SubproblemStatuses() const { return status_.data(); }

  /**
   * @brief Whether the problem of Initialize() still has the sizes (active and
   * constant states, factors) the buffers were allocated for. When false, the
   * arrays above do not match the problem: call Initialize() again. Host only.
   */
  bool SizesMatch() const;

  /** @brief The problem of the last Initialize(), or nullptr. */
  const Problem *SetUpProblem() const { return problem_; }

 private:
  /** @brief λ = S (S H S + D)⁻¹ S x̄ and the status of every subproblem. */
  void Solve(cudaStream_t stream, internal::SolutionLinearization &at);
  /** @brief From λ: the adjoints, the residual cotangents and the constant states' gradients. */
  void Propagate(cudaStream_t stream, const Problem &problem,
                 const internal::SolutionLinearization &at);
  /** @brief The statuses, read back (synchronizes) unless `real_time`. */
  BackwardSummary Summarize(cudaStream_t stream, bool real_time);

  /// Builds the minimizer's system at the solution (and its restrictions, e.g. active bounds).
  std::function<internal::SolutionLinearization(cudaStream_t, const Problem &)> linearize_;
  SolutionGradientOptions options_;
  const Problem *problem_ = nullptr;
  std::vector<dvector<int>> column_offsets_;  ///< Per state batch: reduced column, -1 constant.
  std::vector<dvector<float>> solution_cotangents_;  ///< Per state batch: x̄.
  std::vector<dvector<float>> constant_gradients_;   ///< Per state batch: dL/d(constant states).
  std::vector<dvector<float>> residual_cotangents_;  ///< Per residual batch: r̄.
  std::vector<dvector<float>> adjoints_;             ///< Per state batch: λ (tangent rows).
  dvector<float> lambda_squared_;                    ///< Per subproblem: ‖λ‖².
  dvector<int> status_;                              ///< Per subproblem: BackwardStatus.
  PinnedVector<int> h_status_;                       ///< Host mirror of status_.
  dvector<float> damping_;                           ///< μ diag(S H S).
  dvector<float> raw_residuals_;                     ///< Raw residuals of one batch (pullbacks).
  dvector<int> skipped_;                             ///< Per factor of one batch: 1 if λ = 0.
  dvector<float> workspace_;                         ///< Loss workspace of one batch (pullbacks).
  /// The sizes Initialize() set the buffers up for (see Sizes()); Backward() checks them.
  std::vector<size_t> sizes_;
};

}  // namespace cunls
