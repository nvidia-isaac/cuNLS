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
 * @file plus.cuh
 * @brief The manifold update x ⊞ δ of one state (a thread), for vectors (with box
 * bounds), SO(2), SO(3), SE(2), SE(3), Sim(2), Sim(3) and the multiply of SL(4). States are
 * row-major ambient matrices; tangents as in cunlsdx/lie/lie.cuh. Device code only: compiles
 * with NVRTC.
 */

#pragma once

#include "cunlsdx/lie/lie.cuh"

namespace cunlsdx {
namespace manifold {

/**
 * x ⊞ δ = x + δ for one vector of `dim` components (`index` its position in the batch), clamped
 * to [lower, upper] in every component δ moves (bounds cycle with period `bound_values`; null
 * lower: no bounds).
 */
__device__ __forceinline__ void VectorPlus(const float *x_vec, const float *delta_vec,
                                           float *result_vec, int index, int dim,
                                           const float *lower, const float *upper,
                                           size_t bound_values) {
  for (int i = 0; i < dim; i++) {
    float v = x_vec[i] + delta_vec[i];
    if (lower != nullptr && delta_vec[i] != 0.f) {
      const size_t k = (static_cast<size_t>(index) * dim + i) % bound_values;
      v = fminf(fmaxf(v, lower[k]), upper[k]);
    }
    result_vec[i] = v;
  }
}

/** x ⊞ δ = x Exp(δ) for one element (4 ambient floats, 1 tangent floats; right perturbation). */
__device__ __forceinline__ void SO2Plus(const float *x, const float *delta, float *result) {
  float theta = delta[0];
  float c = cosf(theta);
  float s = sinf(theta);
  const float *X = x;
  float *R = result;
  float x0 = X[0];
  float x1 = X[1];
  float x2 = X[2];
  float x3 = X[3];
  R[0] = x0 * c + x1 * s;
  R[1] = x0 * (-s) + x1 * c;
  R[2] = x2 * c + x3 * s;
  R[3] = x2 * (-s) + x3 * c;
}

/** x ⊞ δ = x Exp(δ) for one element (9 ambient floats, 3 tangent floats; right perturbation). */
__device__ __forceinline__ void SO3Plus(const float *x, const float *delta, float *result) {
  const float *d = delta;
  float w0 = d[0];
  float w1 = d[1];
  float w2 = d[2];
  float theta2 = w0 * w0 + w1 * w1 + w2 * w2;
  float theta = sqrtf(theta2);
  float A;
  float B;
  if (theta2 < 1e-6f) {
    A = 1.0f - theta2 / 6.0f;
    B = 0.5f - theta2 / 24.0f;
  } else {
    float st = sinf(theta);
    float ct = cosf(theta);
    A = st / theta;
    B = (1.0f - ct) / theta2;
  }
  float e00 = 1.0f - B * (w1 * w1 + w2 * w2);
  float e11 = 1.0f - B * (w0 * w0 + w2 * w2);
  float e22 = 1.0f - B * (w0 * w0 + w1 * w1);
  float e01 = B * w0 * w1 - A * w2;
  float e10 = B * w0 * w1 + A * w2;
  float e02 = B * w0 * w2 + A * w1;
  float e20 = B * w0 * w2 - A * w1;
  float e12 = B * w1 * w2 - A * w0;
  float e21 = B * w1 * w2 + A * w0;

  const float *X = x;
  float *R = result;
  float x0 = X[0];
  float x1 = X[1];
  float x2 = X[2];
  float x3 = X[3];
  float x4 = X[4];
  float x5 = X[5];
  float x6 = X[6];
  float x7 = X[7];
  float x8 = X[8];

  R[0] = x0 * e00 + x1 * e10 + x2 * e20;
  R[1] = x0 * e01 + x1 * e11 + x2 * e21;
  R[2] = x0 * e02 + x1 * e12 + x2 * e22;
  R[3] = x3 * e00 + x4 * e10 + x5 * e20;
  R[4] = x3 * e01 + x4 * e11 + x5 * e21;
  R[5] = x3 * e02 + x4 * e12 + x5 * e22;
  R[6] = x6 * e00 + x7 * e10 + x8 * e20;
  R[7] = x6 * e01 + x7 * e11 + x8 * e21;
  R[8] = x6 * e02 + x7 * e12 + x8 * e22;
}

/** x ⊞ δ = x Exp(δ) for one element (9 ambient floats, 3 tangent floats; right perturbation). */
__device__ __forceinline__ void SE2Plus(const float *x, const float *delta, float *result) {
  // T = Exp(delta); result = x * T.
  float T[9];
  lie::ExpSE2(delta, T);
  const float c = T[0];
  const float s = T[3];
  const float tx = T[2];
  const float ty = T[5];

  const float *X = x;
  float *R = result;
  float x0 = X[0];
  float x1 = X[1];
  float x2 = X[2];
  float x3 = X[3];
  float x4 = X[4];
  float x5 = X[5];
  float x6 = X[6];
  float x7 = X[7];
  float x8 = X[8];

  R[0] = x0 * c + x1 * s;
  R[1] = x0 * (-s) + x1 * c;
  R[2] = x0 * tx + x1 * ty + x2;
  R[3] = x3 * c + x4 * s;
  R[4] = x3 * (-s) + x4 * c;
  R[5] = x3 * tx + x4 * ty + x5;
  R[6] = x6 * c + x7 * s;
  R[7] = x6 * (-s) + x7 * c;
  R[8] = x6 * tx + x7 * ty + x8;
}

/** x ⊞ δ = x Exp(δ) for one element (16 ambient floats, 6 tangent floats; right perturbation). */
__device__ __forceinline__ void SE3Plus(const float *x, const float *delta, float *result) {
  const float *d = delta;
  float w0 = d[0], w1 = d[1], w2 = d[2];
  float v0 = d[3], v1 = d[4], v2 = d[5];

  const float theta2 = w0 * w0 + w1 * w1 + w2 * w2;
  const float theta = sqrtf(theta2);
  float A, B, C;
  if (theta2 < 1e-6f) {
    A = 1.0f - theta2 / 6.0f;
    B = 0.5f - theta2 / 24.0f;
    C = 1.0f / 6.0f - theta2 / 120.0f;
  } else {
    const float st = sinf(theta), ct = cosf(theta);
    A = st / theta;
    B = (1.0f - ct) / theta2;
    C = (1.0f - A) / theta2;
  }

  const float j00 = 1.0f - C * (w1 * w1 + w2 * w2);
  const float j01 = C * w0 * w1 - B * w2;
  const float j02 = C * w0 * w2 + B * w1;
  const float j10 = C * w0 * w1 + B * w2;
  const float j11 = 1.0f - C * (w0 * w0 + w2 * w2);
  const float j12 = C * w1 * w2 - B * w0;
  const float j20 = C * w0 * w2 - B * w1;
  const float j21 = C * w1 * w2 + B * w0;
  const float j22 = 1.0f - C * (w0 * w0 + w1 * w1);

  const float tx = j00 * v0 + j01 * v1 + j02 * v2;
  const float ty = j10 * v0 + j11 * v1 + j12 * v2;
  const float tz = j20 * v0 + j21 * v1 + j22 * v2;

  const float r00 = 1.0f - B * (w1 * w1 + w2 * w2);
  const float r01 = B * w0 * w1 - A * w2;
  const float r02 = B * w0 * w2 + A * w1;
  const float r10 = B * w0 * w1 + A * w2;
  const float r11 = 1.0f - B * (w0 * w0 + w2 * w2);
  const float r12 = B * w1 * w2 - A * w0;
  const float r20 = B * w0 * w2 - A * w1;
  const float r21 = B * w1 * w2 + A * w0;
  const float r22 = 1.0f - B * (w0 * w0 + w1 * w1);

  const float *xm = x;
  float *om = result;

#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const float xr0 = xm[r * 4 + 0];
    const float xr1 = xm[r * 4 + 1];
    const float xr2 = xm[r * 4 + 2];
    const float xr3 = xm[r * 4 + 3];
    om[r * 4 + 0] = xr0 * r00 + xr1 * r10 + xr2 * r20;
    om[r * 4 + 1] = xr0 * r01 + xr1 * r11 + xr2 * r21;
    om[r * 4 + 2] = xr0 * r02 + xr1 * r12 + xr2 * r22;
    om[r * 4 + 3] = xr0 * tx + xr1 * ty + xr2 * tz + xr3;
  }
}

/** x ⊞ δ = x Exp(δ) for one element (9 ambient floats, 4 tangent floats; right perturbation). */
__device__ __forceinline__ void Sim2Plus(const float *x, const float *delta, float *result) {
  const float *xi = delta;
  float ux = xi[0], uy = xi[1], theta = xi[2], lambda = xi[3];

  const float c = cosf(theta);
  const float s = sinf(theta);
  const float inv_scale = expf(-lambda);

  float X, thetaY;
  lie::Sim2VCoefficients(theta, lambda, &X, &thetaY);
  const float tx = X * ux - thetaY * uy;
  const float ty = thetaY * ux + X * uy;

  const float e00 = c, e01 = -s, e02 = tx;
  const float e10 = s, e11 = c, e12 = ty;
  const float e20 = 0.0f, e21 = 0.0f, e22 = inv_scale;

  const float *xm = x;
  float *rm = result;

#pragma unroll
  for (int r = 0; r < 3; ++r) {
    const float xr0 = xm[r * 3 + 0];
    const float xr1 = xm[r * 3 + 1];
    const float xr2 = xm[r * 3 + 2];
    rm[r * 3 + 0] = xr0 * e00 + xr1 * e10 + xr2 * e20;
    rm[r * 3 + 1] = xr0 * e01 + xr1 * e11 + xr2 * e21;
    rm[r * 3 + 2] = xr0 * e02 + xr1 * e12 + xr2 * e22;
  }
}

/** x ⊞ δ = x Exp(δ) for one element (16 ambient floats, 7 tangent floats; right perturbation). */
__device__ __forceinline__ void Sim3Plus(const float *x, const float *delta, float *result) {
  const float *xi = delta;
  float w1 = xi[0], w2 = xi[1], w3 = xi[2];
  float u1 = xi[3], u2 = xi[4], u3 = xi[5];
  float lambda = xi[6];

  const float theta2 = w1 * w1 + w2 * w2 + w3 * w3;

  // The Sim(3) exponential coefficients (shared with ComputeLogSim3): float32-safe at small angles
  // and small log-scales, where the closed forms cancel.
  float A1, A2, P_c, Q_c, R_c;
  lie::Sim3VCoefficients(theta2, lambda, &A1, &A2, &P_c, &Q_c, &R_c);

  const float ct_val = 1.0f - A2 * theta2;
  const float e00 = ct_val + A2 * w1 * w1;
  const float e01 = A2 * w1 * w2 - A1 * w3;
  const float e02 = A2 * w1 * w3 + A1 * w2;
  const float e10 = A2 * w2 * w1 + A1 * w3;
  const float e11 = ct_val + A2 * w2 * w2;
  const float e12 = A2 * w2 * w3 - A1 * w1;
  const float e20 = A2 * w3 * w1 - A1 * w2;
  const float e21 = A2 * w3 * w2 + A1 * w1;
  const float e22 = ct_val + A2 * w3 * w3;

  const float diag = P_c - R_c * theta2;
  const float dot_wu = w1 * u1 + w2 * u2 + w3 * u3;
  const float cx = w2 * u3 - w3 * u2;
  const float cy = w3 * u1 - w1 * u3;
  const float cz = w1 * u2 - w2 * u1;
  const float e03 = diag * u1 + Q_c * cx + R_c * w1 * dot_wu;
  const float e13 = diag * u2 + Q_c * cy + R_c * w2 * dot_wu;
  const float e23 = diag * u3 + Q_c * cz + R_c * w3 * dot_wu;

  const float e33 = expf(-lambda);

  const float *xm = x;
  float *rm = result;

#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const float xr0 = xm[r * 4 + 0];
    const float xr1 = xm[r * 4 + 1];
    const float xr2 = xm[r * 4 + 2];
    const float xr3 = xm[r * 4 + 3];
    rm[r * 4 + 0] = xr0 * e00 + xr1 * e10 + xr2 * e20;
    rm[r * 4 + 1] = xr0 * e01 + xr1 * e11 + xr2 * e21;
    rm[r * 4 + 2] = xr0 * e02 + xr1 * e12 + xr2 * e22;
    rm[r * 4 + 3] = xr0 * e03 + xr1 * e13 + xr2 * e23 + xr3 * e33;
  }
}

/** x ⊞ δ for SL(4), second half: result = x Exp(δ), given Exp(δ) (row-major 4 x 4 each). */
__device__ __forceinline__ void SL4Multiply(const float *x, const float *exp_delta, float *result) {
  const float *A = x;
  const float *B = exp_delta;
  float *C = result;

#define DOT4(row, col)                                                 \
  (A[row * 4 + 0] * B[0 * 4 + col] + A[row * 4 + 1] * B[1 * 4 + col] + \
   A[row * 4 + 2] * B[2 * 4 + col] + A[row * 4 + 3] * B[3 * 4 + col])

  C[0] = DOT4(0, 0);
  C[1] = DOT4(0, 1);
  C[2] = DOT4(0, 2);
  C[3] = DOT4(0, 3);
  C[4] = DOT4(1, 0);
  C[5] = DOT4(1, 1);
  C[6] = DOT4(1, 2);
  C[7] = DOT4(1, 3);
  C[8] = DOT4(2, 0);
  C[9] = DOT4(2, 1);
  C[10] = DOT4(2, 2);
  C[11] = DOT4(2, 3);
  C[12] = DOT4(3, 0);
  C[13] = DOT4(3, 1);
  C[14] = DOT4(3, 2);
  C[15] = DOT4(3, 3);
#undef DOT4
}

/** x ⊞ δ = x Exp(δ) for SL(4) (16 ambient floats, 15 tangent floats; right perturbation). */
__device__ __forceinline__ void SL4Plus(const float *x, const float *delta, float *result) {
  float E[16];
  lie::ExpSL4(delta, E);
  SL4Multiply(x, E, result);
}

}  // namespace manifold
}  // namespace cunlsdx
