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
#include "cunls/minimizer/backward.h"
#include "cunls/minimizer/linear_system.h"
#include "cunls/minimizer/minimizer_state.h"
#include "cunls/minimizer/problem.h"
#include "cunls/minimizer/problem_partition.h"

namespace cunls {
namespace internal {

/**
 * @brief The adjoint step of a minimizer's backward pass (internal; see
 * Minimizer::Backward): from the cotangent x̄ of the solution to the
 * residual cotangents of every factor and the gradients of the constant
 * states, on a linear system the minimizer built at the solution.
 *
 *   1. Solve():     λ = (H + μ diag H)⁻¹ x̄ with the system's own solver and
 *                   modifications (column scale, the caller's mask), and a
 *                   status per subproblem (singular solves get λ = 0).
 *   2. Propagate(): per factor r̄ = -C J̃ λ (C: the loss or AL transform
 *                   whose Jacobian the system holds, pulled back by the
 *                   batch that owns it) and per constant state Σ J̃ᵀ(-J̃ λ).
 *   3. Summarize(): the statuses read back into a BackwardSummary.
 *
 * SetUp() lays the free columns out and sizes every buffer once per
 * structure (Minimizer::Initialize), so the steps allocate nothing and can be
 * captured into a CUDA graph.
 */
class Adjoint {
 public:
  /**
   * @brief Per state batch, each state's first column in the reduced system
   * (-1 for constant states), and every buffer of the steps.
   */
  void SetUp(cudaStream_t stream, const Problem &problem, const ProblemPartition &partition,
             size_t num_columns);

  /**
   * @brief Writes rhs = S x̄ (x̄ of the free states, zero where the system's
   * mask holds a column), solves (S H S + D) z = rhs and returns λ = S z in
   * `lambda`, then classifies every subproblem: NoFreeStates, SingularSystem
   * (failed or non-finite solve; its λ rows are zeroed), NotConverged (the
   * forward termination reason is not a convergence) or Ok.
   *
   * @param system The system built at the solution; its column scale and
   *        mask (if any) are used, the damping is set here.
   * @param column_scale S, or nullptr without column scaling.
   * @param termination The forward solve's TerminationReason per subproblem.
   */
  void Solve(cudaStream_t stream, const BackwardBuffers &buffers, const BackwardOptions &options,
             LinearSystem &system, const dvector<float> *column_scale, ProblemPartition &partition,
             const int *termination, dvector<float> &rhs, dvector<float> &lambda);

  /**
   * @brief From λ: the residual cotangents of every residual batch (natural
   * factor order, pulled back to the raw residuals) and the constant states'
   * gradients (accumulated).
   *
   * @param state The states of the solution (the minimizer's copies, which
   *        the item state pointers address).
   * @param jacobians The per-item Jacobians of the system (loss-corrected), in
   *        the system's evaluation order.
   * @param analytic Per residual batch: Jacobians in the system's evaluation
   *        order (analytic) or natural order (numeric differentiation).
   */
  void Propagate(cudaStream_t stream, const Problem &problem, const MinimizerState &state,
                 const LinearSystem &system, const float *jacobians,
                 const std::vector<bool> &analytic, const dvector<float> &lambda,
                 const BackwardBuffers &buffers);

  /**
   * @brief The summary of the last Solve(): statuses read back (synchronizes
   * the stream) unless `real_time`, then status kOk and no counts.
   */
  BackwardSummary Summarize(cudaStream_t stream, bool real_time);

 private:
  std::vector<dvector<int>> column_offsets_;  ///< Per state batch: reduced column, -1 constant.
  std::vector<int> count_;                    ///< Per state batch: active states.
  std::vector<int> tangent_;                  ///< Per state batch: tangent size.
  dvector<float> lambda_squared_;             ///< Per subproblem: ‖λ‖².
  dvector<int> status_;                       ///< Per subproblem: BackwardStatus.
  PinnedVector<int> h_status_;                ///< Host mirror of status_.
  dvector<float> damping_;                    ///< μ diag(S H S).
  dvector<float> raw_residuals_;              ///< Raw residuals of one batch (pullbacks).
  dvector<float> workspace_;                  ///< Loss workspace of one batch (pullbacks).
  std::vector<dvector<int2>> factor_states_;  ///< Per residual batch: LocateFactorStates.
};

}  // namespace internal
}  // namespace cunls
