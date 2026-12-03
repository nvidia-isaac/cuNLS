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

#include <cstddef>
#include <string>
#include <vector>

namespace cunls {

/**
 * @brief Per-subproblem outcome of Minimizer::Backward.
 *
 * Ordered by severity: BackwardSummary::status is the largest value over the
 * subproblems.
 */
enum class BackwardStatus : int {
  /** Gradient at the solution of a converged (or real-time, fixed-iteration) solve. */
  kOk = 0,
  /** Nothing to differentiate (every state constant); the gradients are zero. */
  kNoFreeStates = 1,
  /**
   * The forward solve stopped without converging (iteration cap, rejected
   * steps): the gradient is that of the linearization at the final states,
   * which are not a stationary point. Fix: raise max_num_iterations or loosen
   * the tolerances.
   */
  kNotConverged = 2,
  /**
   * H at the solution could not be factored, or gave a non-finite solution
   * (a gauge freedom no constant state fixes, a state no factor constrains);
   * the subproblem's gradients are zero. Fix: hold a state constant, add a
   * prior, or set BackwardOptions::damping > 0.
   */
  kSingularSystem = 3,
};

/** @brief Number of BackwardStatus values. */
constexpr int kNumBackwardStatuses = 4;

/** @brief Name of a BackwardStatus ("Ok", "NotConverged", ...). */
const char *ToString(BackwardStatus status);

/**
 * @brief Options of Minimizer::Backward.
 *
 * Robust losses: the forward system drops a loss's negative curvature (ρ'' < 0,
 * the Triggs correction is applied only for ρ'' > 0, as in Ceres), so the
 * backward pass differentiates the solution with the robust weights ρ' frozen
 * at the solution (the iteratively-reweighted approximation). It is exact for
 * the trivial loss and where ρ'' = 0 (Huber's quadratic zone).
 */
struct BackwardOptions {
  /**
   * μ of the regularized adjoint system (H + μ diag(H)) λ = x̄. 0 (default)
   * gives the exact implicit gradient; a small positive value gives a
   * gradient for gauge-free problems (H singular), at the cost of a bias.
   */
  float damping = 0.0f;
};

/** @brief Result of Minimizer::Backward. */
struct BackwardSummary {
  /** Most severe status over the subproblems (kOk in real time: nothing is read back). */
  BackwardStatus status = BackwardStatus::kOk;
  /** Subproblems per BackwardStatus (empty in real time). */
  std::vector<size_t> num_problems_by_status;
  /** What happened, with the fix when a subproblem is not kOk. */
  std::string message;
  /** Host wall time of the call [ms]. */
  double time_ms = 0.0;
};

/**
 * @brief Inputs and outputs of Minimizer::Backward, one device array (or
 * nullptr) per state batch and per residual batch of the problem.
 *
 * Layouts are the minimizer's tangent conventions: a state batch's array holds
 * NumActiveStates() x TangentSize() floats (row i = state i, in the order of
 * the state's Plus, e.g. [ω, v] for SE(3), right-perturbed); a residual
 * batch's array holds NumActiveFactors() x ResidualsSize() floats (row f =
 * factor f, natural factor order).
 */
struct BackwardBuffers {
  /**
   * [in] x̄ = dL/dx* per state batch (problem order), or nullptr for zero.
   * Rows of constant states are ignored.
   */
  std::vector<const float *> solution_cotangents;
  /**
   * [out, accumulated] dL/d(state) per state batch for its constant states,
   * or nullptr when not needed. Rows of free states are left unchanged (their
   * gradient is zero: the solution does not depend on the initial guess).
   */
  std::vector<float *> constant_state_gradients;
  /**
   * [out, overwritten] r̄ = dL/dr per residual batch (problem order), the
   * cotangent of the factor's raw residuals at the solution, or nullptr when
   * not needed. The gradient of any factor input z (measurement, parameter)
   * is then (∂r/∂z)ᵀ r̄, which the factor (or its framework, e.g. PyTorch
   * autograd) computes.
   */
  std::vector<float *> residual_cotangents;
};

}  // namespace cunls
