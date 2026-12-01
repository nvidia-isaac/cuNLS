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
 * @file so3.cuh
 * @brief SO(3): skew matrices, Exp / Log, the left Jacobian and its inverse, and the
 * small 3 x 3 products the other groups build on. *
 * Conventions: right perturbation X Exp(δ); matrices row-major; SE(2) tangent
 * [v_x, v_y, θ], SE(3) tangent [φ, ρ] with t = J_l(φ) ρ.
 * Device code only: compiles with NVRTC.
 */

#pragma once

#include "cunlsdx/core/memory.cuh"

namespace cunlsdx {
namespace lie {

/**
 * (a/2) cot(a/2) and (1 - (a/2) cot(a/2)) / a, accurate in float32 for all a
 * in (-2 pi, 2 pi): a series below |a| = 0.5 (where the second cancels).
 */
__device__ __forceinline__ void HalfCotCoefficients(float a, float *half_cot, float *rest) {
  const float a2 = a * a;
  if (fabsf(a) < 0.5f) {
    const float q =
        1.0f / 12.0f + a2 * (1.0f / 720.0f + a2 * (1.0f / 30240.0f + a2 * (1.0f / 1209600.0f)));
    *half_cot = 1.0f - a2 * q;
    *rest = a * q;
  } else {
    const float h = 0.5f * a;
    *half_cot = h * cosf(h) / sinf(h);
    *rest = (1.0f - *half_cot) / a;
  }
}

/** [v]_x (3x3, rows `pitch` apart). */
__device__ __forceinline__ void SkewMatrix(const float *v, float *ptr, const size_t pitch) {
  ptr[0 * pitch + 0] = 0;
  ptr[0 * pitch + 1] = -v[2];
  ptr[0 * pitch + 2] = v[1];
  ptr[1 * pitch + 0] = v[2];
  ptr[1 * pitch + 1] = 0;
  ptr[1 * pitch + 2] = -v[0];
  ptr[2 * pitch + 0] = -v[1];
  ptr[2 * pitch + 1] = v[0];
  ptr[2 * pitch + 2] = 0;
}

/**
 * k1 I + k2 [phi]_x + k3 phi phi^T (rows `pitch` apart); below |phi| = tol,
 * I + k4 [phi]_x (the first-order form of every caller).
 */
__device__ __forceinline__ void RodriguesMatrix(const float *phi, float k1, float k2, float k3,
                                                float k4, float *ptr, const size_t pitch,
                                                float tol = 1e-5f) {
  float theta = norm3df(phi[0], phi[1], phi[2]);
  if (theta < tol) {
    ptr[0 * pitch + 0] = 1;
    ptr[0 * pitch + 1] = -k4 * phi[2];
    ptr[0 * pitch + 2] = k4 * phi[1];
    ptr[1 * pitch + 0] = k4 * phi[2];
    ptr[1 * pitch + 1] = 1;
    ptr[1 * pitch + 2] = -k4 * phi[0];
    ptr[2 * pitch + 0] = -k4 * phi[1];
    ptr[2 * pitch + 1] = k4 * phi[0];
    ptr[2 * pitch + 2] = 1;
    return;
  }
  float a = k2 * phi[2];
  float b = k2 * phi[1];
  float c = k2 * phi[0];
  float phi01 = k3 * phi[0] * phi[1];
  float phi02 = k3 * phi[0] * phi[2];
  float phi12 = k3 * phi[1] * phi[2];
  ptr[0 * pitch + 0] = k1 + k3 * phi[0] * phi[0];
  ptr[0 * pitch + 1] = -a + phi01;
  ptr[0 * pitch + 2] = b + phi02;
  ptr[1 * pitch + 0] = a + phi01;
  ptr[1 * pitch + 1] = k1 + k3 * phi[1] * phi[1];
  ptr[1 * pitch + 2] = -c + phi12;
  ptr[2 * pitch + 0] = -b + phi02;
  ptr[2 * pitch + 1] = c + phi12;
  ptr[2 * pitch + 2] = k1 + k3 * phi[2] * phi[2];
}

/**
 * sin(θ)/θ, (1 - cos θ)/θ² and (θ - sin θ)/θ³ for θ = |phi|, accurate in
 * float32 at every angle: 1 - cos θ = 2 sin²(θ/2) (no cancellation) and a
 * series for the third below θ = 0.3 (the direct forms lose all precision
 * near θ = 1e-4).
 */
__device__ __forceinline__ void SO3Coefficients(float theta, float *sin_over, float *one_minus_cos,
                                                float *theta_minus_sin) {
  const float t2 = theta * theta;
  if (theta < 0.3f) {
    *sin_over = 1.f - t2 / 6.f + t2 * t2 / 120.f;
    *one_minus_cos = 0.5f - t2 / 24.f + t2 * t2 / 720.f;
    *theta_minus_sin = 1.f / 6.f - t2 / 120.f + t2 * t2 / 5040.f;
  } else {
    const float h = sinf(0.5f * theta);
    const float s = sinf(theta);
    *sin_over = s / theta;
    *one_minus_cos = 2.f * h * h / t2;
    *theta_minus_sin = (theta - s) / (t2 * theta);
  }
}

/** R = Exp(phi) (Rodrigues; rows `pitch` apart). */
__device__ __forceinline__ void ExpSO3(const float *phi, float *ptr, const size_t pitch) {
  const float theta = norm3df(phi[0], phi[1], phi[2]);
  float a, b, c;
  SO3Coefficients(theta, &a, &b, &c);
  // I + a [phi]x + b [phi]x² = (1 - b θ²) I + a [phi]x + b phi phi^T
  RodriguesMatrix(phi, 1.f - b * theta * theta, a, b, 1, ptr, pitch);
}

/** J_l(phi) of SO(3) (rows `pitch` apart). J_r(phi) = J_l(-phi). */
__device__ __forceinline__ void SO3JacobianLeft(const float *phi, float *ptr, const size_t pitch) {
  const float theta = norm3df(phi[0], phi[1], phi[2]);
  float a, b, c;
  SO3Coefficients(theta, &a, &b, &c);
  // I + b [phi]x + c [phi]x² = (1 - c θ²) I + b [phi]x + c phi phi^T, 1 - c θ² = a
  RodriguesMatrix(phi, a, b, c, 0.5, ptr, pitch);
}

/** J_l(phi)^{-1} of SO(3) (rows `pitch` apart). J_r^{-1}(phi) = J_l^{-1}(-phi). */
__device__ __forceinline__ void SO3JacobianLeftInverse(const float *phi, float *ptr,
                                                       const size_t pitch) {
  const float theta = norm3df(phi[0], phi[1], phi[2]);
  // I - [phi]x / 2 + k [phi]x², k = (1 - h) / θ² with h = (θ/2) cot(θ/2);
  // HalfCotCoefficients gives h and (1 - h) / θ without cancellation.
  float h, rest;
  HalfCotCoefficients(theta, &h, &rest);
  const float k = theta > 0.f ? rest / theta : 1.f / 12.f;
  RodriguesMatrix(phi, h, -0.5f, k, -0.5, ptr, pitch);
}

/**
 * Coefficients of J_l(phi)^{-1} = h I - [phi]x / 2 + k phi phi^T of SO(3):
 * h = (θ/2) cot(θ/2), k = (1 - h) / θ² (HalfCotCoefficients, no cancellation
 * at small angles). Even in phi: J_l(-phi)^{-1} = J_r(phi)^{-1} has the same h, k.
 */
__device__ __forceinline__ void SO3JacobianLeftInverseCoefficients(const float *phi, float *h,
                                                                   float *k) {
  const float theta = norm3df(phi[0], phi[1], phi[2]);
  float rest;
  HalfCotCoefficients(theta, h, &rest);
  *k = theta > 0.f ? rest / theta : 1.f / 12.f;
}

/**
 * Row `r` (0..2) of J_l(phi)^{-1} = h I - [phi]x / 2 + k phi phi^T of SO(3),
 * with h, k from SO3JacobianLeftInverseCoefficients (the same values as
 * SO3JacobianLeftInverse). For kernels that need one row per thread or rows in
 * registers; `r` may be a runtime value (no dynamic indexing).
 */
__device__ __forceinline__ void SO3JacobianLeftInverseRow(const float *phi, float h, float k, int r,
                                                          float *row) {
  // Row r of [phi]x = [[0, -z, y], [z, 0, -x], [-y, x, 0]], and phi_r.
  const float s0 = r == 0 ? 0.f : (r == 1 ? phi[2] : -phi[1]);
  const float s1 = r == 0 ? -phi[2] : (r == 1 ? 0.f : phi[0]);
  const float s2 = r == 0 ? phi[1] : (r == 1 ? -phi[0] : 0.f);
  const float pr = r == 0 ? phi[0] : (r == 1 ? phi[1] : phi[2]);
  row[0] = (r == 0 ? h : 0.f) - 0.5f * s0 + k * pr * phi[0];
  row[1] = (r == 1 ? h : 0.f) - 0.5f * s1 + k * pr * phi[1];
  row[2] = (r == 2 ? h : 0.f) - 0.5f * s2 + k * pr * phi[2];
}

/** phi = Log(R) (rows of R `rotation_pitch` apart), accurate at every angle in float32. */
__device__ __forceinline__ void LogSO3(const float *rotation_matrix, const size_t rotation_pitch,
                                       float *twist) {
  float trace = 0;
#pragma unroll
  for (int i = 0; i < 3; i++) {
    trace += rotation_matrix[i * rotation_pitch + i];
  }
  twist[0] = twist[1] = twist[2] = 0.f;

  // v = vee((R - R^T) / 2) = sin(theta) n. theta = atan2(|v|, cos(theta)) is
  // accurate at every angle in float32; acos((trace - 1) / 2) is not near 0,
  // and cutting off near the identity zeroed residuals up to ~3e-3 rad.
  const float v0 =
      0.5f * (rotation_matrix[2 * rotation_pitch + 1] - rotation_matrix[1 * rotation_pitch + 2]);
  const float v1 =
      0.5f * (rotation_matrix[0 * rotation_pitch + 2] - rotation_matrix[2 * rotation_pitch + 0]);
  const float v2 =
      0.5f * (rotation_matrix[1 * rotation_pitch + 0] - rotation_matrix[0 * rotation_pitch + 1]);
  const float sin_theta = norm3df(v0, v1, v2);
  const float cos_theta = 0.5f * (trace - 1.0f);
  const float theta = atan2f(sin_theta, cos_theta);

  if (cos_theta < 0.f && sin_theta < 1e-3f) {
    // Near pi, sin(theta) ~ 0 and v carries no reliable axis. The symmetric
    // part gives it exactly at any angle: (R + R^T) / 2 - cos(theta) I =
    // (1 - cos(theta)) n n^T. Take the column with the largest diagonal
    // (best conditioned) and fix the sign with v = sin(theta) n.
    const float b00 = rotation_matrix[0] - cos_theta;
    const float b11 = rotation_matrix[rotation_pitch + 1] - cos_theta;
    const float b22 = rotation_matrix[2 * rotation_pitch + 2] - cos_theta;
    int best = 0;
    if (b11 > b00 && b11 >= b22) best = 1;
    if (b22 > b00 && b22 > b11) best = 2;
    auto sym = [&](int r, int c) {
      return 0.5f * (rotation_matrix[r * rotation_pitch + c] +
                     rotation_matrix[c * rotation_pitch + r]) -
             (r == c ? cos_theta : 0.f);
    };
    float n0 = sym(0, best), n1 = sym(1, best), n2 = sym(2, best);
    const float sq = n0 * n0 + n1 * n1 + n2 * n2;
    if (sq > 0.0f) {
      float scale = theta * rsqrtf(sq);
      if (n0 * v0 + n1 * v1 + n2 * v2 < 0.f) scale = -scale;
      twist[0] = n0 * scale;
      twist[1] = n1 * scale;
      twist[2] = n2 * scale;
    }
    return;
  }

  // theta / sin(theta), with its series near 0 (theta ~ sin(theta) there).
  const float k = sin_theta > 1e-4f ? theta / sin_theta : 1.f + sin_theta * sin_theta / 6.f;
  twist[0] = k * v0;
  twist[1] = k * v1;
  twist[2] = k * v2;
}

/** C = A B (3x3, contiguous row-major). */
__device__ __forceinline__ void MatMul3x3(const float *A, const float *B, float *C) {
#pragma unroll
  for (int i = 0; i < 3; i++) {
#pragma unroll
    for (int j = 0; j < 3; j++) {
      C[i * 3 + j] =
          A[i * 3 + 0] * B[0 * 3 + j] + A[i * 3 + 1] * B[1 * 3 + j] + A[i * 3 + 2] * B[2 * 3 + j];
    }
  }
}

/** B += scale A (3x3). */
__device__ __forceinline__ void ScaleAdd3x3(const float *A, float scale, float *B) {
#pragma unroll
  for (int i = 0; i < 9; i++) B[i] += scale * A[i];
}

/** C += scale A B (3x3). */
__device__ __forceinline__ void MatMulAdd3x3(const float *A, const float *B, float scale,
                                             float *C) {
#pragma unroll
  for (int i = 0; i < 3; i++) {
#pragma unroll
    for (int j = 0; j < 3; j++) {
      C[i * 3 + j] += scale * (A[i * 3 + 0] * B[0 * 3 + j] + A[i * 3 + 1] * B[1 * 3 + j] +
                               A[i * 3 + 2] * B[2 * 3 + j]);
    }
  }
}

/** out = M v (3x3 times 3, row-major). */
__device__ inline void MatVec3x3(const float *__restrict__ M, const float *__restrict__ v,
                                 float *__restrict__ out) {
#pragma unroll
  for (int r = 0; r < 3; ++r) {
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      s += M[r * 3 + k] * v[k];
    }
    out[r] = s;
  }
}

/** M⁻¹ (3x3, row-major) by cofactors; false (Minv untouched) if |det M| < 1e-12. */
__device__ inline bool Inverse3x3(const float *__restrict__ M, float *__restrict__ Minv) {
  float c0 = M[4] * M[8] - M[5] * M[7];
  float c1 = -(M[3] * M[8] - M[5] * M[6]);
  float c2 = M[3] * M[7] - M[4] * M[6];
  float det = M[0] * c0 + M[1] * c1 + M[2] * c2;
  if (fabsf(det) < 1e-12f) {
    return false;
  }
  float inv_det = 1.0f / det;
  Minv[0] = c0 * inv_det;
  Minv[1] = (-(M[1] * M[8] - M[2] * M[7])) * inv_det;
  Minv[2] = (M[1] * M[5] - M[2] * M[4]) * inv_det;
  Minv[3] = c1 * inv_det;
  Minv[4] = (M[0] * M[8] - M[2] * M[6]) * inv_det;
  Minv[5] = (-(M[0] * M[5] - M[2] * M[3])) * inv_det;
  Minv[6] = c2 * inv_det;
  Minv[7] = (-(M[0] * M[7] - M[1] * M[6])) * inv_det;
  Minv[8] = (M[0] * M[4] - M[1] * M[3]) * inv_det;
  return true;
}

}  // namespace lie
}  // namespace cunlsdx
