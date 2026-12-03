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

#include <vector>

#include "cunls/common/pinned_vector.h"
#include "cunls/common/types.h"
#include "cunls/minimizer/backward/backward.h"
#include "cunls/minimizer/linearization/linear_system.h"
#include "cunls/minimizer/minimizer_state.h"
#include "cunls/minimizer/problem/problem.h"
#include "cunls/minimizer/problem_partition.h"

namespace cunls {
namespace internal {

/**
 * @brief The implicit differentiation of a minimizer's solution (internal):
 * the part of Minimizer::Backward that comes after the minimizer has built
 * its linear system at the solution x*, and the buffers of the backward pass.
 *
 * At x* the cost's gradient vanishes, so for a loss L(x*) the gradients of
 * the problem's inputs follow from one solve with the Gauss-Newton H:
 *
 *   Solve():      λ = (H + μ diag H)⁻¹ x̄, x̄ = SolutionCotangents(), with the
 *                 system's own scale and mask; a status per subproblem
 *                 (singular subproblems get λ = 0).
 *   Propagate():  per factor the residual cotangent r̄ = -C J λ (C: the
 *                 transform from the factor's raw residuals to the rows the
 *                 system holds: its robust loss, or the augmented-Lagrangian
 *                 rows of a constraint batch), and per constant state
 *                 Σ Jᵀ r̄. Any input z a residual reads then has the gradient
 *                 (∂r/∂z)ᵀ r̄, which the owner of the residual computes.
 *   Summarize():  the statuses, read back unless in real time.
 *
 * SetUp() sizes every buffer once per structure (Minimizer::Initialize): a
 * backward pass allocates nothing, so it can be captured into a CUDA graph.
 */
class ImplicitGradient {
 public:
  /** @brief Lays the free columns out and sizes every buffer for `problem`. */
  void SetUp(cudaStream_t stream, const Problem &problem, const ProblemPartition &partition,
             size_t num_columns);

  /**
   * @brief x̄ = dL/dx* of state batch `k`: NumActiveStates() x TangentSize()
   * floats (tangent rows) the caller writes before a backward pass; rows of
   * constant states are ignored.
   */
  float *SolutionCotangents(size_t k);
  /** @brief dL/d(state) of state batch `k`'s constant states (tangent rows; free rows 0). */
  const float *ConstantStateGradients(size_t k) const;
  /** @brief r̄ = dL/dr of residual batch `i`: NumActiveFactors() x ResidualsSize() floats. */
  const float *ResidualCotangents(size_t i) const;

  /**
   * @brief λ = S (S H S + D)⁻¹ S x̄ on `system` (built at the solution, with
   * the caller's mask), and the status of every subproblem.
   *
   * @param damping μ: D = μ diag(S H S) (0: none).
   * @param column_scale S, or nullptr without column scaling.
   * @param termination The forward solve's TerminationReason per subproblem.
   */
  void Solve(cudaStream_t stream, float damping, LinearSystem &system,
             const dvector<float> *column_scale, ProblemPartition &partition,
             const int *termination, dvector<float> &rhs, dvector<float> &lambda);

  /**
   * @brief From λ: the residual cotangents and the constant states' gradients.
   *
   * @param state The solution (the minimizer's copies, which the state
   *        pointers of `state` address).
   * @param jacobians The system's per-item Jacobians (loss-corrected).
   * @param analytic Per residual batch: Jacobians in the system's evaluation
   *        order (analytic) or natural order (numeric differentiation).
   */
  void Propagate(cudaStream_t stream, const Problem &problem, const MinimizerState &state,
                 const LinearSystem &system, const float *jacobians,
                 const std::vector<bool> &analytic, const dvector<float> &lambda);

  /** @brief The last Solve()'s statuses, read back (synchronizes) unless `real_time`. */
  BackwardSummary Summarize(cudaStream_t stream, bool real_time);

 private:
  std::vector<dvector<int>> column_offsets_;  ///< Per state batch: reduced column, -1 constant.
  std::vector<dvector<float>> solution_cotangents_;  ///< Per state batch: x̄.
  std::vector<dvector<float>> constant_gradients_;   ///< Per state batch: dL/d(constant states).
  std::vector<dvector<float>> residual_cotangents_;  ///< Per residual batch: r̄.
  dvector<float> lambda_squared_;                    ///< Per subproblem: ‖λ‖².
  dvector<int> status_;                              ///< Per subproblem: BackwardStatus.
  PinnedVector<int> h_status_;                       ///< Host mirror of status_.
  dvector<float> damping_;                           ///< μ diag(S H S).
  dvector<float> raw_residuals_;                     ///< Raw residuals of one batch (pullbacks).
  dvector<float> workspace_;                         ///< Loss workspace of one batch (pullbacks).
};

}  // namespace internal
}  // namespace cunls
