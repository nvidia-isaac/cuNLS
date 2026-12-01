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
 * @file curvature.cuh
 * @brief The step curvature terms δᵀHδ and δᵀ diag(H) δ that LM step control
 * (step/lm_gn.cuh) needs, row by row. Device code only: compiles with NVRTC.
 */

#pragma once

namespace cunlsdx {
namespace normal {

/** @brief One row's share of the step curvature terms of LM step control. */
struct Curvature {
  float matrix;    ///< δ_i (Hδ)_i: summed over rows, δᵀHδ.
  float diagonal;  ///< δ_i² H_ii: summed over rows, δᵀ diag(H) δ.
};

/**
 * @brief Row i's share of δᵀHδ and δᵀ diag(H) δ for a dense, undamped H (row `h_row`, n
 * entries). Sum the rows (one per thread, then a warp or block reduction) and pass the totals to
 * step::ClassifyLmStep as matrix_weight and diag_weight.
 */
__device__ inline Curvature DenseCurvatureRow(const float *h_row, int n, const float *delta,
                                              int i) {
  float hd = 0.f;
  for (int j = 0; j < n; ++j) hd += h_row[j] * delta[j];
  return {delta[i] * hd, delta[i] * delta[i] * h_row[i]};
}

}  // namespace normal
}  // namespace cunlsdx
