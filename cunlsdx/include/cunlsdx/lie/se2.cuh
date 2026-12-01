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
 * @file se2.cuh
 * @brief SE(2): inverse, Exp / Log, the right Jacobian and its inverse, and the compact
 * (cos θ, sin θ, x, y) element. *
 * Conventions: right perturbation X Exp(δ); matrices row-major; SE(2) tangent
 * [v_x, v_y, θ], SE(3) tangent [φ, ρ] with t = J_l(φ) ρ.
 * Device code only: compiles with NVRTC.
 */

#pragma once

#include "cunlsdx/core/memory.cuh"
#include "cunlsdx/lie/so3.cuh"

namespace cunlsdx {
namespace lie {

/** T^{-1} = [R^T, -R^T t; 0 0 1] for T = [R t; 0 0 1]. */
__device__ __forceinline__ void InverseSE2(const float *T, float *Ti) {
  const float r00 = T[0], r01 = T[1], tx = T[2];
  const float r10 = T[3], r11 = T[4], ty = T[5];
  Ti[0] = r00;
  Ti[1] = r10;
  Ti[2] = -(r00 * tx + r10 * ty);
  Ti[3] = r01;
  Ti[4] = r11;
  Ti[5] = -(r01 * tx + r11 * ty);
  Ti[6] = 0.0f;
  Ti[7] = 0.0f;
  Ti[8] = 1.0f;
}

/**
 * SE(2) right-Jacobian inverse J_r^{-1}(xi) (row-major 3x3) for xi = [v1, v2, a]:
 * [[c, -a/2, v1 r + v2/2], [a/2, c, v2 r - v1/2], [0, 0, 1]], with c, r from
 * HalfCotCoefficients. J_l^{-1}(xi) = J_r^{-1}(-xi).
 */
__device__ __forceinline__ void SE2JrInv(float v1, float v2, float a, float *J) {
  float c, r;
  HalfCotCoefficients(a, &c, &r);
  J[0] = c;
  J[1] = -0.5f * a;
  J[2] = v1 * r + 0.5f * v2;
  J[3] = 0.5f * a;
  J[4] = c;
  J[5] = v2 * r - 0.5f * v1;
  J[6] = 0.0f;
  J[7] = 0.0f;
  J[8] = 1.0f;
}

/** Exp of SE(2): xi = [v_x, v_y, theta] -> row-major 3x3 T (series near 0, no cancellation). */
__device__ __forceinline__ void ExpSE2(const float *xi, float *T) {
  const float vx = xi[0], vy = xi[1], w = xi[2];
  const float c = cosf(w);
  const float s = sinf(w);
  // sin(w) / w and (1 - cos w) / w = 2 sin^2(w/2) / w (no cancellation).
  float sinw_over_w, one_minus_cosw_over_w;
  if (fabsf(w) < 1e-2f) {
    const float w2 = w * w;
    sinw_over_w = 1.0f - w2 / 6.0f;
    one_minus_cosw_over_w = w * (0.5f - w2 / 24.0f);
  } else {
    const float sh = sinf(0.5f * w);
    sinw_over_w = s / w;
    one_minus_cosw_over_w = 2.0f * sh * sh / w;
  }
  T[0] = c;
  T[1] = -s;
  T[2] = vx * sinw_over_w - vy * one_minus_cosw_over_w;
  T[3] = s;
  T[4] = c;
  T[5] = vx * one_minus_cosw_over_w + vy * sinw_over_w;
  T[6] = 0.0f;
  T[7] = 0.0f;
  T[8] = 1.0f;
}

/**
 * Log of SE(2): row-major 3x3 T -> xi = [v_x, v_y, theta], with
 * V^{-1} = [[h, theta/2], [-theta/2, h]], h = (theta/2) cot(theta/2).
 */
__device__ __forceinline__ void LogSE2(const float *T, float *xi) {
  const float c = T[0], s = T[3], tx = T[2], ty = T[5];  // load first: xi may alias T
  const float theta = atan2f(s, c);
  float h, unused;
  HalfCotCoefficients(theta, &h, &unused);
  xi[0] = h * tx + 0.5f * theta * ty;
  xi[1] = -0.5f * theta * tx + h * ty;
  xi[2] = theta;
}

/**
 * SE(2) right Jacobian J_r(xi) (row-major 3x3), the inverse of SE2JrInv:
 * J_r^{-1} = [[M, m], [0, 1]] gives J_r = [[M^{-1}, -M^{-1} m], [0, 1]], with
 * M = [[c, -a/2], [a/2, c]]. J_l(xi) = J_r(-xi).
 */
__device__ __forceinline__ void SE2Jr(float v1, float v2, float a, float *J) {
  float Ji[9];
  SE2JrInv(v1, v2, a, Ji);
  const float c = Ji[0], h = Ji[3];  // M = [[c, -h], [h, c]]
  const float inv = 1.0f / (c * c + h * h);
  const float m00 = c * inv, m01 = h * inv, m10 = -h * inv, m11 = c * inv;  // M^{-1}
  J[0] = m00;
  J[1] = m01;
  J[2] = -(m00 * Ji[2] + m01 * Ji[5]);
  J[3] = m10;
  J[4] = m11;
  J[5] = -(m10 * Ji[2] + m11 * Ji[5]);
  J[6] = 0.0f;
  J[7] = 0.0f;
  J[8] = 1.0f;
}

/** SE(2) element as (cos θ, sin θ, x, y): the 4 non-trivial entries of the 3x3 storage. */
struct SE2Element {
  float c, s, x, y;
};

/** Loads an SE(2) element from its row-major 3x3 storage through the read-only cache. */
__device__ __forceinline__ SE2Element LoadSE2Element(const float *T) {
  return {LoadReadOnly(T + 0), LoadReadOnly(T + 3), LoadReadOnly(T + 2), LoadReadOnly(T + 5)};
}

/** a b of two SE(2) elements. */
__device__ __forceinline__ SE2Element ComposeSE2(const SE2Element &a, const SE2Element &b) {
  return {a.c * b.c - a.s * b.s, a.s * b.c + a.c * b.s, a.c * b.x - a.s * b.y + a.x,
          a.s * b.x + a.c * b.y + a.y};
}

/** a^{-1} of an SE(2) element. */
__device__ __forceinline__ SE2Element InverseSE2Element(const SE2Element &a) {
  return {a.c, -a.s, -(a.c * a.x + a.s * a.y), a.s * a.x - a.c * a.y};
}

}  // namespace lie
}  // namespace cunlsdx
