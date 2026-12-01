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
 * @file multipliers.cuh
 * @brief Augmented Lagrangian, per constraint row: the violation that drives the outer loop,
 * and the first-order multiplier update. A row's constraint value c is an equality c = 0 or an
 * inequality c <= 0. Device code only: compiles with NVRTC.
 */

#pragma once

namespace cunlsdx {
namespace al {

/**
 * @brief Violation of one constraint row: |c| for an equality, max(c, 0) for an inequality;
 * +inf for a NaN c, so a failed evaluation never counts as satisfied. An inequality at
 * c = -inf is satisfied (violation 0): that is the row of an unbounded side of a box bound,
 * lower - x with lower = -inf (factor/bound.cuh). A subproblem's violation is the max over its
 * rows (non-negative, so an integer atomicMax on the bits works).
 */
__device__ inline float RowViolation(float c, bool inequality) {
  if (isnan(c)) return __int_as_float(0x7f800000);  // +inf (NVRTC has no INFINITY macro)
  return inequality ? fmaxf(c, 0.f) : fabsf(c);
}

/**
 * @brief First-order multiplier update λ + ρ c with the row's penalty ρ, after an inner solve;
 * an inequality multiplier is kept non-negative.
 */
__device__ inline float UpdatedMultiplier(float lambda, float rho, float c, bool inequality) {
  const float updated = lambda + rho * c;
  return inequality ? fmaxf(updated, 0.f) : updated;
}

}  // namespace al
}  // namespace cunlsdx
