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
#include <vector>

#include "cunls/common/pinned_vector.h"
#include "cunls/common/types.h"
#include "cunls/minimizer/backward/backward.h"
#include "cunls/minimizer/minimizer.h"

namespace cunls {

class AugmentedLagrangianMinimizer;

/** @brief Options of SolutionGradient. */
struct SolutionGradientOptions {
  /**
   * μ of the backward system (H + μ diag H) λ = x̄. 0 (default) gives the
   * exact implicit gradient; a small positive value gives a gradient for
   * problems whose H is singular at the solution (a gauge freedom no constant
   * state fixes), at the cost of a bias.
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
 * once with the minimizer's own linear system and writes, per factor, the
 * cotangent of its raw residuals r̄ = dL/dr. The gradient of any input z of a
 * factor is then (∂r/∂z)ᵀ r̄; the gradients of the constant states are
 * written too. The initial values of free states have no gradient (the
 * solution does not depend on them locally), nor does the structure.
 *
 * Exact for linear least squares and at zero residual; otherwise the
 * second-order residual terms are dropped, as in the solve. Robust losses:
 * the robust weights are frozen at the solution (the solve drops a loss's
 * negative curvature, as Ceres does). With an AugmentedLagrangianMinimizer,
 * components held at an active bound have zero sensitivity and constraint
 * batches are differentiated through their augmented-Lagrangian rows (the
 * KKT sensitivity up to O(1/ρ)); their r̄ is that of the constraint values.
 *
 * Usage, after `minimizer.Minimize(stream, problem)`:
 * @code
 *   SolutionGradient gradient(minimizer);
 *   gradient.Initialize(stream, problem);             // once per structure
 *   // write dL/dx* into gradient.SolutionCotangents(k), then
 *   gradient.Backward(stream, problem);
 *   // read gradient.ResidualCotangents(i), gradient.ConstantStateGradients(k)
 * @endcode
 * Initialize() sizes every buffer: Backward() allocates nothing and, with
 * MinimizerOptions::real_time, reads nothing back, so it can be captured into
 * a CUDA graph. The minimizer must outlive this object; the minimizer is not
 * changed beyond its linear system (rebuilt at the next Minimize()).
 */
class SolutionGradient {
 public:
  /** @brief The gradient of `minimizer`'s solutions (Gauss-Newton, Levenberg-Marquardt). */
  explicit SolutionGradient(Minimizer &minimizer, const SolutionGradientOptions &options = {});
  /** @brief The gradient of `minimizer`'s solutions (bounds and constraints, see above). */
  explicit SolutionGradient(AugmentedLagrangianMinimizer &minimizer,
                            const SolutionGradientOptions &options = {});

  /**
   * @brief Sets up for `problem` (the problem the minimizer solves): lays its
   * free columns out and sizes every buffer; SolutionCotangents() start at
   * zero. Call again when the problem's structure changes. Allocates.
   */
  void Initialize(cudaStream_t stream, const Problem &problem);

  /**
   * @brief x̄ = dL/dx* for the next Backward() of state batch `k` (problem
   * order): a device array of NumActiveStates() x TangentSize() floats, one
   * row per state in tangent coordinates (the state's Plus convention, e.g.
   * [ω, v] for SE(3)). Rows of constant states are ignored.
   */
  float *SolutionCotangents(size_t k);

  /**
   * @brief The gradients of the last Minimize(problem)'s solution: reads
   * SolutionCotangents() and writes ResidualCotangents() and
   * ConstantStateGradients(). Re-linearizes at the solution (the problem's
   * states) and runs one linear solve.
   *
   * When every state is constant there is nothing to solve: the outputs
   * (ResidualCotangents(), ConstantStateGradients(), Adjoints()) are zero.
   *
   * @return Status per subproblem (counts, the most severe, message with the
   *         fix); with MinimizerOptions::real_time nothing is read back
   *         (status kOk, no counts).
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
   * the direction in which an input changes the loss through the solution.
   * dL/dθ = -λᵀ ∂(∇F)/∂θ for any input θ, with ∇F = Σ Jᵀr the cost gradient:
   * ResidualCotangents() is its part through the residual values; the part
   * through the Jacobians (Σ rᵀ ∂(Jλ)/∂θ, zero at zero residual and for inputs
   * the Jacobians do not depend on) needs λ. Valid until the next Backward().
   */
  const float *Adjoints(size_t k) const;

  /** @brief The problem of the last Initialize(), or nullptr. */
  const Problem *SetUpProblem() const { return problem_; }

 private:
  /** @brief λ = S (S H S + D)⁻¹ S x̄ and the status of every subproblem. */
  void Solve(cudaStream_t stream, internal::SolutionLinearization &at);
  /** @brief From λ: the residual cotangents and the constant states' gradients. */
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
  dvector<float> workspace_;                         ///< Loss workspace of one batch (pullbacks).
  /// The sizes Initialize() set the buffers up for (see Sizes()); Backward() checks them.
  std::vector<size_t> sizes_;
};

}  // namespace cunls
