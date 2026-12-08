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
 * @file factor_items.h
 * @brief The evaluation layout of cuNLS's factor kernels: where an evaluation's states, residuals
 * and Jacobians live. Plain data, usable from host and device code.
 *
 * A factor batch has N factors (measurements), each reading B states and producing m residuals
 * whose Jacobian has J = sum of the states' tangent sizes columns. One call evaluates n
 * **items**; item t evaluates factor f(t) at its own B states and writes its own rows:
 *
 *   - f(t) = factor_ids[t], or t % N without factor_ids (n = k N evaluates the batch k times);
 *   - state b of item t: state_pointers[t * B + b] (each state stored as its ambient floats);
 *   - residuals[t * m + r], r in [0, m);
 *   - Jacobian: row-major m x J block at jacobians[t * m * J], element (r, c) at
 *     jacobians[(t * m + r) * J + c], columns state by state; null when not requested.
 *
 * Measurements are indexed by f(t), everything else by t. FactorBatch::Evaluate has the same
 * contract. The kernels gather an item's inputs from this layout and call cuNLSDx's one-factor
 * functions (cunlsdx/factor/).
 */

#pragma once

#if defined(__CUDACC__)
#define CUNLS_HD __host__ __device__
#else
#define CUNLS_HD
#endif

namespace cunls {

/** @brief The items of one factor evaluation (see the file comment). */
struct FactorItems {
  int num_items = 0;                             ///< n: items to evaluate.
  int num_factors = 0;                           ///< N: factors (measurements) in the batch.
  const int *factor_ids = nullptr;               ///< f(t) per item, or null for t % N.
  float const *const *state_pointers = nullptr;  ///< n * B state pointers.
  float *residuals = nullptr;                    ///< n * m residuals.
  float *jacobians = nullptr;                    ///< n * m * J Jacobian entries, or null.

  /**
   * @brief The factor (measurement) an item evaluates.
   * @param item [in] The item, in [0, num_items).
   * @return factor_ids[item], or item % num_factors without factor_ids.
   */
  CUNLS_HD int Factor(int item) const {
    if (factor_ids != nullptr) {
      return factor_ids[item];
    }
    return item < num_factors ? item : item % num_factors;
  }

  /**
   * @brief The residual rows of an item, or nullptr when the evaluation skips residuals.
   * @param item [in] The item, in [0, num_items).
   * @param rows [in] m, residuals per item.
   */
  CUNLS_HD float *ItemResiduals(int item, int rows) const {
    return residuals != nullptr ? residuals + static_cast<long long>(item) * rows : nullptr;
  }

  /**
   * @brief The Jacobian block of an item, or nullptr when the evaluation skips Jacobians.
   * @param item [in] The item, in [0, num_items).
   * @param entries [in] m J, Jacobian entries per item.
   */
  CUNLS_HD float *ItemJacobian(int item, int entries) const {
    return jacobians != nullptr ? jacobians + static_cast<long long>(item) * entries : nullptr;
  }
};

}  // namespace cunls
