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
 * @file quaternion.cuh
 * @brief Quaternions (x, y, z, w) to rotation matrices.
 * Device code only: compiles with NVRTC.
 */

#pragma once

namespace cunlsdx {
namespace lie {

/**
 * R (row-major 3x3) of the quaternion q = (x, y, z, w). With kNormalize, q is
 * normalized first (it need not have unit length); otherwise q must be unit.
 */
template <bool kNormalize>
__device__ __forceinline__ void QuatToMatrix(const float *q, float *R) {
  float x = q[0], y = q[1], z = q[2], w = q[3];
  if constexpr (kNormalize) {
    const float n = rsqrtf(x * x + y * y + z * z + w * w);
    x *= n;
    y *= n;
    z *= n;
    w *= n;
  }
  R[0] = 1.f - 2.f * (y * y + z * z);
  R[1] = 2.f * (x * y - z * w);
  R[2] = 2.f * (x * z + y * w);
  R[3] = 2.f * (x * y + z * w);
  R[4] = 1.f - 2.f * (x * x + z * z);
  R[5] = 2.f * (y * z - x * w);
  R[6] = 2.f * (x * z - y * w);
  R[7] = 2.f * (y * z + x * w);
  R[8] = 1.f - 2.f * (x * x + y * y);
}

}  // namespace lie
}  // namespace cunlsdx
