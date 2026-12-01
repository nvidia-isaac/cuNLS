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

/**
 * @file lm_gn.cuh
 * @brief Per-subproblem step control of Gauss-Newton and Levenberg-Marquardt: the
 * outcome and convergence codes, the damping of the normal equations and its update, and the
 * accept / reject and convergence decision after a step. Device code only: compiles with NVRTC.
 *
 * One LM iteration of a subproblem, with the normal equations H δ = -g of
 * cunlsdx/normal/assembly.cuh:
 *   1. λ = UpdatedLambda(...) from the previous step's outcome;
 *   2. H_ii += DampingEntry(λ, H_ii, min_diagonal) for every row i (keep the undamped diagonal);
 *   3. solve (H + λD) δ = -g with any linear solver (the caller's choice);
 *   4. evaluate the cost at x ⊞ δ (cunlsdx/manifold/plus.cuh);
 *   5. ClassifyLmStep(...) with δᵀHδ and δᵀDδ (H and D undamped): keep x ⊞ δ unless it rejects.
 */

#pragma once

namespace cunlsdx {
namespace step {

/** @brief What step control decided for a subproblem's step. */
enum StepOutcome : int {
  kStepInactive = 0,      ///< The subproblem was not iterating (converged, frozen or capped).
  kStepTaken = 1,         ///< Accepted by the minimizer's rule.
  kStepLineSearched = 2,  ///< Taken because the line search lowered the cost.
  kStepRejected = 3,      ///< Rejected; the states are kept.
  kStepConverged = 4,     ///< The subproblem converged (step taken if the cost did not rise).
};

/** @brief Why a subproblem converged (0: not yet). */
enum Convergence : int {
  kNotConverged = 0,
  kCostTolerance = 2,               ///< The cost fell below the cost tolerance.
  kStateTolerance = 3,              ///< The squared step norm fell below the state tolerance.
  kRelativeReductionTolerance = 4,  ///< LM: the predicted relative reduction became tiny.
  kNoCostDecrease = 5,              ///< GN: a full step did not lower the cost.
};

/** @brief The Levenberg-Marquardt damping schedule. */
struct DampingRule {
  float initial_lambda, lambda_min, lambda_max, lambda_upscale, lambda_downscale,
      lambda_downscale_threshold, min_diagonal;
};

/**
 * @brief The damping λ after a step: initial on the first iteration; after the k-th consecutive
 * rejection multiplied by lambda_upscale 2^(k-1) (Nielsen), floored at lambda_min; after a good
 * taken step (quality above the threshold) multiplied by lambda_downscale; else unchanged.
 */
__device__ inline float UpdatedLambda(const DampingRule &o, bool first, float lambda, int outcome,
                                      int rejected, float quality) {
  if (first) return o.initial_lambda;
  if (outcome == kStepRejected) {
    // Nielsen's escalation: the k-th consecutive rejection multiplies by
    // lambda_upscale * 2^(k-1). Floored at lambda_min first, so an initial
    // lambda of 0 can grow.
    return fminf(
        fmaxf(lambda, o.lambda_min) * o.lambda_upscale * ldexpf(1.f, min(rejected - 1, 30)),
        o.lambda_max);
  }
  if (outcome == kStepTaken && quality > o.lambda_downscale_threshold) {
    return fminf(fmaxf(lambda * o.lambda_downscale, o.lambda_min), o.lambda_max);
  }
  // A step taken by the line search keeps the damping: the step length is the
  // line search's job.
  return lambda;
}

/**
 * @brief The LM damping of one row of the normal equations: λ max(diagonal, min_diagonal), added
 * to the row's diagonal entry before the solve. `diagonal` is the undamped H_ii (D = diag(H),
 * floored so that a row with no curvature is still damped).
 */
__device__ inline float DampingEntry(float lambda, float diagonal, float min_diagonal) {
  return lambda * fmaxf(diagonal, min_diagonal);
}

/** @brief When a step is accepted and when a subproblem has converged. */
struct StepTolerances {
  float state_tolerance;               ///< Converged once |δ|² is below this.
  float cost_tolerance;                ///< Converged once the new cost is below this.
  float relative_reduction_tolerance;  ///< LM: converged once predicted / cost is below this.
  float step_accept_threshold;         ///< LM: a step is taken iff its quality reaches this.
};

/** @brief Step control's decision on one subproblem's step. */
struct StepDecision {
  float quality;  ///< LM: actual / predicted cost reduction (ρ); GN: new cost / cost.
  bool reject;    ///< Keep the old states.
  int converged;  ///< A Convergence code (kNotConverged: keep iterating).
};

/**
 * @brief The LM decision on a step δ that solved (H + λD) δ = -g. The model predicts the cost
 * reduction ½ δᵀHδ + λ δᵀDδ (H, D undamped; cost = ½ Σ ρ), so ρ = (cost - new_cost) / predicted.
 * The step is rejected unless ρ >= step_accept_threshold (a NaN ρ, from a non-finite cost,
 * rejects).
 *
 * @param cost Cost before the step.
 * @param new_cost Cost at x ⊞ δ.
 * @param step_squared |δ|².
 * @param diag_weight δᵀDδ, D = diag(H) without the min_diagonal floor. The floor only applies to
 *        unknowns the residuals (almost) do not observe, diag(H) below min_diagonal: their
 *        gradient entries and steps are (near) zero, so the floor's term is negligible.
 * @param matrix_weight δᵀHδ.
 * @param lambda The damping λ the step was solved with.
 */
__device__ inline StepDecision ClassifyLmStep(float cost, float new_cost, float step_squared,
                                              float diag_weight, float matrix_weight, float lambda,
                                              const StepTolerances &tol) {
  const float predicted = (0.5f * matrix_weight + lambda * diag_weight) / cost;
  const float rho = (1.f - new_cost / cost) / predicted;
  int reason = kNotConverged;
  if (step_squared < tol.state_tolerance) {
    reason = kStateTolerance;
  } else if (predicted < tol.relative_reduction_tolerance) {
    reason = kRelativeReductionTolerance;
  } else if (new_cost < tol.cost_tolerance) {
    reason = kCostTolerance;
  }
  return {rho, !(rho >= tol.step_accept_threshold), reason};
}

/**
 * @brief The fraction of the cost below which a float32 cost difference is rounding noise: the
 * residuals carry a relative error of a few ulps, so Σ (|r_old|² - |r_new|²) / 2 is uncertain by
 * about this times the cost even when summed item by item.
 */
constexpr float kCostResolution = 2e-6f;

/**
 * @brief The LM decision on a step from its actual reduction and the gradient at both ends, for
 * float32 solves that must converge below the resolution of the cost.
 *
 * Two float32 effects stop ClassifyLmStep short of the optimum once part of the cost is
 * irreducible (a target out of reach, a state held at a bound, an augmented-Lagrangian residual
 * balancing the objective):
 *
 * - cost - new_cost cannot resolve a reduction below about 1e-7 cost. The caller sums the actual
 *   reduction item by item instead, Σ_i (r_old,i - r_new,i)(r_old,i + r_new,i) / 2 per item (or
 *   ρ_old - ρ_new for a robust item), which is exact where residuals do not change.
 * - Near a constrained optimum the items' reductions cancel each other (objective against
 *   constraint), and the Gauss-Newton model can be off by the curvature it omits (Σ r ∇²r: the
 *   multiplier times the constraint's curvature), so steps must still be judged, below
 *   kCostResolution · cost where the cost cannot judge them. The gradient g = Jᵀr has no such
 *   floor (its terms cancel to float32 precision of the forces, ~1e-7, not of the cost): a step
 *   whose predicted reduction is below the resolution is taken iff it lowers |g|² (quality 1 or 0).
 *
 * Otherwise as ClassifyLmStep: ρ = actual / predicted, taken iff ρ >= step_accept_threshold; a step
 * whose predicted reduction is not positive, or whose new cost is not finite, is rejected.
 *
 * @param cost Cost before the step.
 * @param actual_reduction cost - new_cost, summed item by item.
 * @param new_cost Cost at x ⊞ δ.
 * @param step_squared, diag_weight, matrix_weight, lambda As for ClassifyLmStep.
 * @param gradient_squared |g|² at x (with any components held at bounds left out).
 * @param new_gradient_squared |g|² at x ⊞ δ, likewise.
 */
__device__ inline StepDecision ClassifyLmReduction(float cost, float actual_reduction,
                                                   float new_cost, float step_squared,
                                                   float diag_weight, float matrix_weight,
                                                   float lambda, float gradient_squared,
                                                   float new_gradient_squared,
                                                   const StepTolerances &tol) {
  const float predicted_reduction = 0.5f * matrix_weight + lambda * diag_weight;
  const bool descent = predicted_reduction > 0.f;
  const bool resolved = predicted_reduction > kCostResolution * fabsf(cost);
  float rho;
  if (!descent) {
    rho = 0.f;  // the model does not predict a decrease: more damping follows
  } else if (resolved) {
    rho = actual_reduction / predicted_reduction;
  } else {
    rho = new_gradient_squared < gradient_squared ? 1.f : 0.f;
  }
  int reason = kNotConverged;
  if (step_squared < tol.state_tolerance) {
    reason = kStateTolerance;
  } else if (descent && predicted_reduction / cost < tol.relative_reduction_tolerance) {
    reason = kRelativeReductionTolerance;
  } else if (new_cost < tol.cost_tolerance) {
    reason = kCostTolerance;
  }
  return {rho, !isfinite(new_cost) || !descent || !(rho >= tol.step_accept_threshold), reason};
}

/**
 * @brief The Gauss-Newton decision on a full step: rejected unless the cost fell (a NaN cost
 * rejects); converged on a tiny step, a small cost, or no decrease.
 */
__device__ inline StepDecision ClassifyGnStep(float cost, float new_cost, float step_squared,
                                              const StepTolerances &tol) {
  const float quality = new_cost / cost;
  const bool lowered = quality < 1.f;
  int reason = kNotConverged;
  if (step_squared < tol.state_tolerance) {
    reason = kStateTolerance;
  } else if (new_cost < tol.cost_tolerance) {
    reason = kCostTolerance;
  } else if (!lowered) {
    reason = kNoCostDecrease;
  }
  return {quality, !lowered, reason};
}

/**
 * @brief The Gauss-Newton decision from the actual reduction and the gradient at both ends (see
 * ClassifyLmReduction): the step is taken iff the reduction is positive, or, where the reduction
 * is below kCostResolution · cost, iff it lowers |g|².
 */
__device__ inline StepDecision ClassifyGnReduction(float cost, float actual_reduction,
                                                   float new_cost, float step_squared,
                                                   float gradient_squared,
                                                   float new_gradient_squared,
                                                   const StepTolerances &tol) {
  const float quality = new_cost / cost;
  const bool resolved = fabsf(actual_reduction) > kCostResolution * fabsf(cost);
  const bool lowered = isfinite(new_cost) && (resolved ? actual_reduction > 0.f
                                                       : new_gradient_squared < gradient_squared);
  int reason = kNotConverged;
  if (step_squared < tol.state_tolerance) {
    reason = kStateTolerance;
  } else if (new_cost < tol.cost_tolerance) {
    reason = kCostTolerance;
  } else if (!lowered) {
    reason = kNoCostDecrease;
  }
  return {quality, !lowered, reason};
}

}  // namespace step
}  // namespace cunlsdx
