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
 * @file penalty.cuh
 * @brief Augmented Lagrangian: the penalty update of a constraint group after an outer
 * iteration. Device code only: compiles with NVRTC.
 *
 * The augmented-Lagrangian method around an inner NLS solve, per subproblem (cuNLSDx gives the
 * math; the loop and its policy, such as iteration caps, stopping and warm starts, are the
 * engine's):
 *
 *   constraint rows → residuals: AugmentedLagrangianRow (al/residual.cuh), then the inner solve;
 *   v_c = max over the rows of group c of RowViolation (al/multipliers.cuh);
 *   λ = UpdatedMultiplier(λ, ρ_c, c, inequality) for every row, with the ρ_c of the inner solve;
 *   ρ_c = UpdatedPenalty(rule, v_c, v_prev_c, ρ_c, tol, at_cap, &stalled);  v_prev_c = v_c;
 *   stop when max_c v_c <= tol after an inner solve that converged; give up when stalled.
 *
 * The multipliers must be updated with the penalty the inner solve used: λ + ρ c(x) is the
 * multiplier estimate of that subproblem's optimum. With a penalty grown in between (β ρ), the
 * update overshoots λ* by about (β - 1) ρ c, the violation flips sign and grows back, the penalty
 * keeps growing, and the multipliers end as noise far from λ* (seen with β = 4 at a 1e-5
 * tolerance in float32). An engine that keeps the inner solve's penalties in a separate array until
 * the next solve (cuNLS) gets this order either way.
 */

#pragma once

namespace cunlsdx {
namespace al {

/** @brief How the penalty of a constraint group grows. */
struct PenaltyRule {
  float violation_decrease;  ///< Sufficient decrease: v <= violation_decrease · v_prev.
  float penalty_increase;    ///< ρ grows by this factor on insufficient decrease.
  float max_penalty;         ///< ρ never exceeds this.
  float stagnation;          ///< v > stagnation · v_prev is stagnating (cuNLS: 0.9).
};

/**
 * @brief The penalty of one constraint group after an outer iteration. It grows (up to
 * max_penalty) when the group is infeasible (v > tolerance) and its violation did not decrease
 * enough. After an inner solve cut off by its iteration cap (at_cap) only a stagnating violation
 * grows it: a violation still falling is limited by the solve, not the penalty, and a larger
 * penalty would only worsen the conditioning. At max_penalty a stagnating group sets *stalled
 * (the multiplier updates alone still shrink a non-stagnating violation).
 */
__device__ inline float UpdatedPenalty(const PenaltyRule &rule, float violation,
                                       float prev_violation, float penalty, float tolerance,
                                       bool at_cap, bool *stalled) {
  const bool insufficient = !(violation <= rule.violation_decrease * prev_violation);
  const bool stagnating = !(violation <= rule.stagnation * prev_violation);
  if (violation > tolerance && insufficient && (!at_cap || stagnating)) {
    if (penalty >= rule.max_penalty) {
      *stalled = *stalled || stagnating;
    } else {
      penalty = fminf(penalty * rule.penalty_increase, rule.max_penalty);
    }
  }
  return penalty;
}

}  // namespace al
}  // namespace cunlsdx
