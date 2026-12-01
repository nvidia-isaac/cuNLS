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
 * @file se3.cuh
 * @brief SE(3): inverse, adjoint rows, Exp / Log (Q_left), the left Jacobian and its
 * inverse, and composition of 3 x 4 poses. *
 * Conventions: right perturbation X Exp(δ); matrices row-major; SE(2) tangent
 * [v_x, v_y, θ], SE(3) tangent [φ, ρ] with t = J_l(φ) ρ.
 * Device code only: compiles with NVRTC.
 */

#pragma once

#include "cunlsdx/core/memory.cuh"
#include "cunlsdx/lie/so3.cuh"

namespace cunlsdx {
namespace lie {

/** T^{-1} = [R^T, -R^T t; 0 1]; T rows `pitch` apart, Ti contiguous 4x4. */
__device__ __forceinline__ void InverseSE3(const float *T, size_t pitch, float *Ti) {
  const float t1 = T[0 * pitch + 3];
  const float t2 = T[1 * pitch + 3];
  const float t3 = T[2 * pitch + 3];
  // R^T
  Ti[0] = T[0 * pitch + 0];
  Ti[1] = T[1 * pitch + 0];
  Ti[2] = T[2 * pitch + 0];
  Ti[4] = T[0 * pitch + 1];
  Ti[5] = T[1 * pitch + 1];
  Ti[6] = T[2 * pitch + 1];
  Ti[8] = T[0 * pitch + 2];
  Ti[9] = T[1 * pitch + 2];
  Ti[10] = T[2 * pitch + 2];
  Ti[3] = -(Ti[0] * t1 + Ti[1] * t2 + Ti[2] * t3);
  Ti[7] = -(Ti[4] * t1 + Ti[5] * t2 + Ti[6] * t3);
  Ti[11] = -(Ti[8] * t1 + Ti[9] * t2 + Ti[10] * t3);
  Ti[12] = 0.0f;
  Ti[13] = 0.0f;
  Ti[14] = 0.0f;
  Ti[15] = 1.0f;
}

/**
 * Row `row` (0..5) of Ad(T) = [[R, 0], [[t]_x R, R]] for rotation R
 * (row-major 3x3) and translation t.
 */
__device__ __forceinline__ void AdjointSE3Row(const float *R, const float *t, int row, float *out) {
  if (row < 3) {
    out[0] = R[row * 3 + 0];
    out[1] = R[row * 3 + 1];
    out[2] = R[row * 3 + 2];
    out[3] = 0.0f;
    out[4] = 0.0f;
    out[5] = 0.0f;
    return;
  }
  const int i = row - 3;
  // Row i of skew(t) = [[0, -t2, t1], [t2, 0, -t0], [-t1, t0, 0]].
  float skew[9];
  skew[0] = 0;
  skew[1] = -t[2];
  skew[2] = t[1];
  skew[3] = t[2];
  skew[4] = 0;
  skew[5] = -t[0];
  skew[6] = -t[1];
  skew[7] = t[0];
  skew[8] = 0;
  // Explicit rounding order (a*b, then two FMAs), so every caller produces the
  // same bits regardless of how the compiler would contract the expression.
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    out[j] = __fmaf_rn(
        skew[i * 3 + 2], R[2 * 3 + j],
        __fmaf_rn(skew[i * 3 + 1], R[1 * 3 + j], __fmul_rn(skew[i * 3 + 0], R[0 * 3 + j])));
  }
  out[3] = R[i * 3 + 0];
  out[4] = R[i * 3 + 1];
  out[5] = R[i * 3 + 2];
}

/**
 * Same as AdjointSE3Row, but reads R and t from the transform T (row-major,
 * rows `pitch` floats apart) in global memory. For callers where `row` is a
 * runtime value: no dynamically indexed local array, so nothing spills to local
 * memory. Identical arithmetic to AdjointSE3Row, hence identical bits.
 */
__device__ __forceinline__ void AdjointSE3RowFromTransform(const float *T, int pitch, int row,
                                                           float *out) {
  if (row < 3) {
    out[0] = T[row * pitch + 0];
    out[1] = T[row * pitch + 1];
    out[2] = T[row * pitch + 2];
    out[3] = 0.0f;
    out[4] = 0.0f;
    out[5] = 0.0f;
    return;
  }
  const int i = row - 3;
  const float t0 = T[0 * pitch + 3], t1 = T[1 * pitch + 3], t2 = T[2 * pitch + 3];
  // Row i of skew(t) = [[0, -t2, t1], [t2, 0, -t0], [-t1, t0, 0]], built with
  // selects so it stays in registers.
  const float k0 = i == 0 ? 0.0f : (i == 1 ? t2 : -t1);
  const float k1 = i == 0 ? -t2 : (i == 1 ? 0.0f : t0);
  const float k2 = i == 0 ? t1 : (i == 1 ? -t0 : 0.0f);
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    out[j] = __fmaf_rn(k2, T[2 * pitch + j], __fmaf_rn(k1, T[1 * pitch + j], __fmul_rn(k0, T[j])));
  }
  out[3] = T[i * pitch + 0];
  out[4] = T[i * pitch + 1];
  out[5] = T[i * pitch + 2];
}

/**
 * Coefficients A, B, C of Q_left(xi) for |phi| = `phi`: the closed forms
 * cancel catastrophically in float32 for small angles (B loses ~1e-2 relative
 * at phi = 0.05), so their Taylor series is used below 0.3.
 */
__device__ __forceinline__ void QLeftCoefficients(float phi, float *A, float *B, float *C) {
  if (phi < 0.3f) {
    const float p2 = phi * phi, p4 = p2 * p2;
    *A = 1.f / 6.f - p2 / 120.f + p4 / 5040.f;
    *B = 1.f / 24.f - p2 / 720.f + p4 / 40320.f;
    *C = 1.f / 120.f - p2 / 2520.f + p4 / 120960.f;
  } else {
    const float s = sinf(phi), c = cosf(phi);
    const float p2 = phi * phi, p3 = p2 * phi, p4 = p3 * phi, p5 = p4 * phi;
    *A = (phi - s) / p3;
    *B = (p2 * 0.5f + c - 1.f) / p4;
    *C = 0.5f * ((2.f + c) / p4 - 3.f * s / p5);
  }
}

/** Q_left(xi) of SE(3) for xi = [phi, rho] (3x3, rows `Q_pitch` apart). */
__device__ __forceinline__ void QLeftSE3(const float *twist, const size_t Q_pitch, float *Q) {
  float A, B, C;
  QLeftCoefficients(norm3df(twist[0], twist[1], twist[2]), &A, &B, &C);

  float result[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
  float temp[9];
  SkewMatrix(&twist[3], temp, 3);
  ScaleAdd3x3(temp, 0.5f, result);

  float W[9];
  SkewMatrix(twist, W, 3);

  float VW[9];
  MatMul3x3(temp, W, VW);
  ScaleAdd3x3(VW, A, result);
  MatMulAdd3x3(VW, W, B, result);

  float WV[9];
  MatMul3x3(W, temp, WV);
  ScaleAdd3x3(WV, A, result);
  MatMulAdd3x3(W, WV, B, result);

  MatMul3x3(WV, W, temp);  // WVW
  ScaleAdd3x3(temp, A - 3.f * B, result);
  MatMulAdd3x3(temp, W, C, result);
  MatMulAdd3x3(W, temp, C, result);

  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) Q[i * Q_pitch + j] = result[i * 3 + j];
}

/** T = Exp(xi) of SE(3), xi = [phi, rho]: R = Exp(phi), t = J_l(phi) rho (rows `pitch` apart). */
__device__ __forceinline__ void ExpSE3(const float *xi, float *T, const size_t pitch) {
  float J[9];
  SO3JacobianLeft(xi, J, 3);
  ExpSO3(xi, T, pitch);
  for (int i = 0; i < 3; ++i) {
    T[i * pitch + 3] = J[i * 3 + 0] * xi[3] + J[i * 3 + 1] * xi[4] + J[i * 3 + 2] * xi[5];
    T[3 * pitch + i] = 0.f;
  }
  T[3 * pitch + 3] = 1.f;
}

/** xi = Log(T) of SE(3): phi = Log(R), rho = J_l(phi)^{-1} t (rows of T `pitch` apart). */
__device__ __forceinline__ void LogSE3(const float *T, const size_t pitch, float *xi) {
  LogSO3(T, pitch, xi);
  const float t[3] = {T[0 * pitch + 3], T[1 * pitch + 3], T[2 * pitch + 3]};
  float J_inv[9];
  SO3JacobianLeftInverse(xi, J_inv, 3);
  for (int i = 0; i < 3; ++i) {
    xi[3 + i] = J_inv[i * 3 + 0] * t[0] + J_inv[i * 3 + 1] * t[1] + J_inv[i * 3 + 2] * t[2];
  }
}

/** J_l(xi) of SE(3) (6x6, rows `pitch` apart): [[J_l(phi), 0], [Q(xi), J_l(phi)]]. J_r(xi) =
 * J_l(-xi). */
__device__ __forceinline__ void SE3JacobianLeft(const float *xi, float *J, const size_t pitch) {
  float Jl[9], Q[9];
  SO3JacobianLeft(xi, Jl, 3);
  QLeftSE3(xi, 3, Q);
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      J[i * pitch + j] = Jl[i * 3 + j];
      J[i * pitch + 3 + j] = 0.f;
      J[(3 + i) * pitch + j] = Q[i * 3 + j];
      J[(3 + i) * pitch + 3 + j] = Jl[i * 3 + j];
    }
  }
}

/**
 * J_l(xi)^{-1} of SE(3) (6x6, rows `pitch` apart):
 * [[J_l^{-1}, 0], [-J_l^{-1} Q J_l^{-1}, J_l^{-1}]]. J_r^{-1}(xi) = J_l^{-1}(-xi).
 */
__device__ __forceinline__ void SE3JacobianLeftInverse(const float *xi, float *J,
                                                       const size_t pitch) {
  float Ji[9], Q[9], T[9];
  SO3JacobianLeftInverse(xi, Ji, 3);
  QLeftSE3(xi, 3, Q);
  MatMul3x3(Ji, Q, T);
  MatMul3x3(T, Ji, Q);
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      J[i * pitch + j] = Ji[i * 3 + j];
      J[i * pitch + 3 + j] = 0.f;
      J[(3 + i) * pitch + j] = -Q[i * 3 + j];
      J[(3 + i) * pitch + 3 + j] = Ji[i * 3 + j];
    }
  }
}

/** Rows 0..2 of an SE(3) storage matrix (row-major 4x4): R and t, pitch 4, read-only cache. */
__device__ __forceinline__ void LoadSE3Rows(const float *T, float *P) {
#pragma unroll
  for (int i = 0; i < 12; ++i) P[i] = LoadReadOnly(T + i);
}

/**
 * C = A B for SE(3) poses stored as rows 0..2 of row-major 4x4 matrices (pitch
 * 4; row 3 is the implied [0 0 0 1] and is not written). C may not alias A or B.
 */
__device__ __forceinline__ void ComposeSE3(const float *A, const float *B, float *C) {
#pragma unroll
  for (int i = 0; i < 3; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      C[i * 4 + j] = A[i * 4] * B[j] + A[i * 4 + 1] * B[4 + j] + A[i * 4 + 2] * B[8 + j] +
                     (j == 3 ? A[i * 4 + 3] : 0.f);
    }
  }
}

}  // namespace lie
}  // namespace cunlsdx
