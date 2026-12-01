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
 * @file clearance.cuh
 * @brief Clearance factors, c = radius + margin - ‖p - o‖ for the position p of a
 * pose and an obstacle (center o, radius) per factor; c > 0 means the pose is closer than
 * radius + margin (the factor is meant as an inequality constraint c <= 0). Device code only:
 * compiles with NVRTC.
 */

#pragma once

#include "cunlsdx/core/memory.cuh"

namespace cunlsdx {
namespace factor {

/** SE(2) pose vs a disk: obstacle [o_x, o_y, radius] (3 floats); Jacobian 1 x 3 ([v, θ]). */
struct SE2DiskClearance {
  static constexpr int kObstacleSize = 3;  ///< floats per obstacle
  static constexpr int kColumns = 3;       ///< Jacobian columns
  float margin;                            ///< added to every radius

  /**
   * Item body: `T` the item's SE(2) state (row-major 3 x 3), `o` its obstacle. Writes c to
   * out_item[0] and, with kJacobian, the Jacobian row to out_item[1, 1 + kColumns).
   */
  template <bool kJacobian>
  __device__ __forceinline__ void Item(const float *T, const float *o, float *out_item) const {
    // SE(2) storage: [c, -s, x; s, c, y; 0 0 1].
    const float c = LoadReadOnly(T), s = LoadReadOnly(T + 3);
    const float d[2] = {LoadReadOnly(T + 2) - LoadReadOnly(o),
                        LoadReadOnly(T + 5) - LoadReadOnly(o + 1)};
    const float dist = sqrtf(d[0] * d[0] + d[1] * d[1]);
    const float radius = LoadReadOnly(o + 2);
    out_item[0] = radius + margin - dist;
    if constexpr (kJacobian) {
      // ∂c/∂δv = -(dᵀ / ‖d‖) R, ∂c/∂δθ = 0.
      const float u0 = dist > 0.f ? d[0] / dist : 0.f, u1 = dist > 0.f ? d[1] / dist : 0.f;
      out_item[1] = -(u0 * c + u1 * s);
      out_item[2] = -(-u0 * s + u1 * c);
      out_item[3] = 0.f;
    }
  }
};

/** SE(3) pose vs a sphere: obstacle [o_x, o_y, o_z, radius] (4 floats); Jacobian 1 x 6 ([φ, ρ]). */
struct SE3SphereClearance {
  static constexpr int kObstacleSize = 4;  ///< floats per obstacle
  static constexpr int kColumns = 6;       ///< Jacobian columns
  float margin;                            ///< added to every radius

  /**
   * Item body: `T` the item's SE(3) state (row-major 4 x 4), `o` its obstacle. Writes c to
   * out_item[0] and, with kJacobian, the Jacobian row to out_item[1, 1 + kColumns).
   */
  template <bool kJacobian>
  __device__ __forceinline__ void Item(const float *T, const float *o, float *out_item) const {
    // SE(3) storage: row-major 4x4, t in column 3.
    float d[3], R[9];
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      d[i] = LoadReadOnly(T + 4 * i + 3) - LoadReadOnly(o + i);
#pragma unroll
      for (int j = 0; j < 3; ++j) R[3 * i + j] = LoadReadOnly(T + 4 * i + j);
    }
    const float dist = sqrtf(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    const float radius = LoadReadOnly(o + 3);
    out_item[0] = radius + margin - dist;
    if constexpr (kJacobian) {
      // Tangent [φ, ρ]: ∂c/∂δφ = 0, ∂c/∂δρ = -(dᵀ / ‖d‖) R.
      const float inv = dist > 0.f ? 1.f / dist : 0.f;
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        out_item[1 + j] = 0.f;
        out_item[4 + j] = -inv * (d[0] * R[j] + d[1] * R[3 + j] + d[2] * R[6 + j]);
      }
    }
  }
};

}  // namespace factor
}  // namespace cunlsdx
