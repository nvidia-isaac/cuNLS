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
 * @file sim.cuh
 * @brief Sim(2) and Sim(3), T = [R t; 0 1/s]: inverses, the Sim(3) adjoint, the
 * float32-safe Exp coefficients and the inverse right Jacobians. *
 * Conventions: right perturbation X Exp(δ); matrices row-major; SE(2) tangent
 * [v_x, v_y, θ], SE(3) tangent [φ, ρ] with t = J_l(φ) ρ.
 * Device code only: compiles with NVRTC.
 */

#pragma once

#include "cunlsdx/core/memory.cuh"
#include "cunlsdx/lie/se2.cuh"
#include "cunlsdx/lie/se3.cuh"
#include "cunlsdx/lie/so3.cuh"

namespace cunlsdx {
namespace lie {

/** T^{-1} = [R^T, -s R^T t; 0 0 s] for T = [R t; 0 0 1/s]. */
__device__ __forceinline__ void InverseSim2(const float *T, float *Ti) {
  const float r00 = T[0], r01 = T[1], tx = T[2];
  const float r10 = T[3], r11 = T[4], ty = T[5];
  const float inv_s = T[8];
  const float s = __frcp_rn(inv_s);  // == 1.0f / inv_s, bitwise
  Ti[0] = r00;
  Ti[1] = r10;
  Ti[2] = -s * (r00 * tx + r10 * ty);
  Ti[3] = r01;
  Ti[4] = r11;
  Ti[5] = -s * (r01 * tx + r11 * ty);
  Ti[6] = 0.0f;
  Ti[7] = 0.0f;
  Ti[8] = s;
}

/** T^{-1} = [R^T, -s R^T t; 0 s] for T = [R t; 0 1/s], both contiguous 4x4. */
__device__ __forceinline__ void InverseSim3(const float *T, float *Ti) {
  const float r00 = T[0], r01 = T[1], r02 = T[2], tx = T[3];
  const float r10 = T[4], r11 = T[5], r12 = T[6], ty = T[7];
  const float r20 = T[8], r21 = T[9], r22 = T[10], tz = T[11];
  const float inv_s = T[15];
  const float s = __frcp_rn(inv_s);  // == 1.0f / inv_s, bitwise
  Ti[0] = r00;
  Ti[1] = r10;
  Ti[2] = r20;
  Ti[3] = -s * (r00 * tx + r10 * ty + r20 * tz);
  Ti[4] = r01;
  Ti[5] = r11;
  Ti[6] = r21;
  Ti[7] = -s * (r01 * tx + r11 * ty + r21 * tz);
  Ti[8] = r02;
  Ti[9] = r12;
  Ti[10] = r22;
  Ti[11] = -s * (r02 * tx + r12 * ty + r22 * tz);
  Ti[12] = 0.0f;
  Ti[13] = 0.0f;
  Ti[14] = 0.0f;
  Ti[15] = s;
}

/**
 * Sim(3) adjoint (row-major 7x7) of T = [[R, t], [0, 1/s]] (contiguous 4x4):
 * [[R, 0, 0], [s [t]_x R, s R, -s t], [0, 0, 1]].
 */
__device__ __forceinline__ void AdjointSim3(const float *T, float *Ad) {
  const float R00 = T[0], R01 = T[1], R02 = T[2];
  const float R10 = T[4], R11 = T[5], R12 = T[6];
  const float R20 = T[8], R21 = T[9], R22 = T[10];
  const float tx = T[3], ty = T[7], tz = T[11];
  const float s = __frcp_rn(T[15]);  // == 1.0f / T[15], bitwise

  const float A00 = s * (-tz * R10 + ty * R20);
  const float A01 = s * (-tz * R11 + ty * R21);
  const float A02 = s * (-tz * R12 + ty * R22);
  const float A10 = s * (tz * R00 - tx * R20);
  const float A11 = s * (tz * R01 - tx * R21);
  const float A12 = s * (tz * R02 - tx * R22);
  const float A20 = s * (-ty * R00 + tx * R10);
  const float A21 = s * (-ty * R01 + tx * R11);
  const float A22 = s * (-ty * R02 + tx * R12);

  Ad[0] = R00;
  Ad[1] = R01;
  Ad[2] = R02;
  Ad[3] = 0;
  Ad[4] = 0;
  Ad[5] = 0;
  Ad[6] = 0;
  Ad[7] = R10;
  Ad[8] = R11;
  Ad[9] = R12;
  Ad[10] = 0;
  Ad[11] = 0;
  Ad[12] = 0;
  Ad[13] = 0;
  Ad[14] = R20;
  Ad[15] = R21;
  Ad[16] = R22;
  Ad[17] = 0;
  Ad[18] = 0;
  Ad[19] = 0;
  Ad[20] = 0;
  Ad[21] = A00;
  Ad[22] = A01;
  Ad[23] = A02;
  Ad[24] = s * R00;
  Ad[25] = s * R01;
  Ad[26] = s * R02;
  Ad[27] = -s * tx;
  Ad[28] = A10;
  Ad[29] = A11;
  Ad[30] = A12;
  Ad[31] = s * R10;
  Ad[32] = s * R11;
  Ad[33] = s * R12;
  Ad[34] = -s * ty;
  Ad[35] = A20;
  Ad[36] = A21;
  Ad[37] = A22;
  Ad[38] = s * R20;
  Ad[39] = s * R21;
  Ad[40] = s * R22;
  Ad[41] = -s * tz;
  Ad[42] = 0;
  Ad[43] = 0;
  Ad[44] = 0;
  Ad[45] = 0;
  Ad[46] = 0;
  Ad[47] = 0;
  Ad[48] = 1;
}

/**
 * Coefficients of the Sim(2) exponential, float32-safe for all angles and
 * scales: the translation of Exp([u, theta, lambda]) is V u with
 * V = [[X, -Y], [Y, X]] = int_0^1 R(t theta) e^{-(1 - t) lambda} dt, i.e. as
 * complex numbers X + i Y = (e^{i theta} - e^{-lambda}) / z = e^{-lambda} (e^z - 1) / z
 * at z = lambda + i theta. The ratio cancels near z = 0 and switches to its
 * Taylor series there. Shared by the batched Sim(2) exp / log kernels and
 * Similarity2StateBatch::Plus.
 */
__device__ __forceinline__ void Sim2VCoefficients(float theta, float lambda, float *X, float *Y) {
  const float z2 = lambda * lambda + theta * theta;
  if (z2 < 0.25f) {
    // (e^z - 1) / z = sum_k z^k / (k + 1)! = 1 + z/2 (1 + z/3 (... (1 + z/9))).
    float pr = 1.0f, pi = 0.0f;
#pragma unroll
    for (int k = 9; k >= 2; --k) {
      const float inv_k = 1.0f / k;
      const float tr = 1.0f + (lambda * pr - theta * pi) * inv_k;
      pi = (lambda * pi + theta * pr) * inv_k;
      pr = tr;
    }
    const float s_inv = expf(-lambda);
    *X = s_inv * pr;
    *Y = s_inv * pi;
  } else {
    // e^{i theta} - e^{-lambda} = a + i b.
    const float a = cosf(theta) - expf(-lambda);
    const float b = sinf(theta);
    const float inv = 1.0f / z2;
    *X = (a * lambda + b * theta) * inv;
    *Y = (b * lambda - a * theta) * inv;
  }
}

/**
 * Coefficients of the Sim(3) exponential, float32-safe for all angles and
 * scales: R = I + A1 [w]_x + A2 [w]_x^2 and V = P I + Q [w]_x + R [w]_x^2 with
 * V = int_0^1 exp(t [w]_x) exp(-(1 - t) lambda) dt, evaluated as the exact
 * blend of its theta -> 0 and lambda -> 0 limits,
 *   Q = a beta + (1 - a)(A2 - lambda A3),  R = a mu + (1 - a)(A3 - lambda A4),
 *   a = lambda^2 / (lambda^2 + theta^2),
 * where A3 = (1 - A1) / theta^2, A4 = (1/2 - A2) / theta^2,
 * beta = (e^-lambda - 1 + lambda) / lambda^2 and
 * mu = (1 - lambda + lambda^2 / 2 - e^-lambda) / lambda^3. Each cancelling
 * ratio switches to its Taylor series where the direct form loses digits.
 * Shared by the batched Sim(3) exp / log kernels and Similarity3StateBatch::Plus.
 */
__device__ __forceinline__ void Sim3VCoefficients(float theta2, float lambda, float *A1, float *A2,
                                                  float *P, float *Q, float *R) {
  float A3, A4;
  if (theta2 < 0.0625f) {
    const float t = theta2;
    *A1 = 1.0f - t / 6.0f * (1.0f - t / 20.0f * (1.0f - t / 42.0f));
    *A2 = 0.5f - t / 24.0f * (1.0f - t / 30.0f * (1.0f - t / 56.0f));
    A3 = 1.0f / 6.0f - t / 120.0f * (1.0f - t / 42.0f * (1.0f - t / 72.0f));
    A4 = 1.0f / 24.0f - t / 720.0f * (1.0f - t / 56.0f * (1.0f - t / 90.0f));
  } else {
    const float theta = sqrtf(theta2);
    const float sh = sinf(0.5f * theta);
    *A1 = sinf(theta) / theta;
    *A2 = 2.0f * sh * sh / theta2;
    A3 = (1.0f - *A1) / theta2;
    A4 = (0.5f - *A2) / theta2;
  }
  float beta, mu;
  const float l = lambda;
  if (fabsf(l) < 0.5f) {
    // sum_k (-l)^k / (k + 2)!  and  sum_k (-l)^k / (k + 3)!
    beta = 0.5f -
           l / 6.0f *
               (1.0f -
                l / 4.0f *
                    (1.0f - l / 5.0f * (1.0f - l / 6.0f * (1.0f - l / 7.0f * (1.0f - l / 8.0f)))));
    mu = 1.0f / 6.0f -
         l / 24.0f *
             (1.0f -
              l / 5.0f *
                  (1.0f - l / 6.0f * (1.0f - l / 7.0f * (1.0f - l / 8.0f * (1.0f - l / 9.0f)))));
    *P = 1.0f - l * beta;  // (1 - e^-l) / l
  } else {
    const float em1 = expm1f(-l);  // e^-l - 1
    *P = -em1 / l;
    beta = (em1 + l) / (l * l);
    mu = (0.5f * l * l - l - em1) / (l * l * l);
  }
  const float l2 = l * l;
  const float d = l2 + theta2;
  const float a = d > 0.0f ? l2 / d : 0.0f;
  *Q = a * beta + (1.0f - a) * (*A2 - l * A3);
  *R = a * mu + (1.0f - a) * (A3 - l * A4);
}

/**
 * @brief Compute J_r^{-1}(xi) for Sim(2) into a local 4x4 array (row-major).
 *
 * xi = (u1, u2, w, lambda). Exact closed form (series near 0), float32-safe;
 * used by the batched ComputeJacobianRightInverseSim2 kernel and the Sim(2)
 * between factor.
 */
__device__ __forceinline__ void Sim2JrInv(float u1, float u2, float w, float lam, float *Jr) {
  // ad(xi) = [[M, N], [0, 0]] with M = [[lam, -w], [w, lam]] (multiplication
  // by z = lam + i w) and N = [[u2, -u1], [-u1, -u2]], so
  // J_r^{-1} = sum_k B_k^+ / k! ad^k = [[f(M), g(M) N], [0, I]] with
  // f(z) = z / (1 - e^{-z}) and g(z) = (f(z) - 1) / z.
  float fr, fi, gr, gi;
  const float z2 = lam * lam + w * w;
  if (z2 < 0.25f) {
    // Bernoulli series: f = 1 + z/2 + z^2/12 - z^4/720 + z^6/30240 - z^8/1209600.
    const float zr2 = lam * lam - w * w, zi2 = 2.0f * lam * w;  // z^2
    // h(y) = 1/12 - y/720 + y^2/30240 - y^3/1209600 at y = z^2 (complex).
    float hr = -1.0f / 1209600.0f, hi = 0.0f;
    const float coeffs[3] = {1.0f / 30240.0f, -1.0f / 720.0f, 1.0f / 12.0f};
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const float tr = hr * zr2 - hi * zi2 + coeffs[k];
      hi = hr * zi2 + hi * zr2;
      hr = tr;
    }
    // g = 1/2 + z h,  f = 1 + z g.
    gr = 0.5f + lam * hr - w * hi;
    gi = lam * hi + w * hr;
    fr = 1.0f + lam * gr - w * gi;
    fi = lam * gi + w * gr;
  } else {
    // 1 - e^{-z} = a + i b.
    const float e = expf(-lam);
    const float a = 1.0f - e * cosf(w);
    const float b = e * sinf(w);
    const float inv = 1.0f / (a * a + b * b);
    fr = (lam * a + w * b) * inv;
    fi = (w * a - lam * b) * inv;
    // g = (f - 1) / z.
    const float inv_z = 1.0f / z2;
    gr = ((fr - 1.0f) * lam + fi * w) * inv_z;
    gi = (fi * lam - (fr - 1.0f) * w) * inv_z;
  }
  // g(M) N with g(M) = [[gr, -gi], [gi, gr]].
  Jr[0] = fr;
  Jr[1] = -fi;
  Jr[2] = gr * u2 + gi * u1;
  Jr[3] = -gr * u1 + gi * u2;
  Jr[4] = fi;
  Jr[5] = fr;
  Jr[6] = gi * u2 - gr * u1;
  Jr[7] = -gi * u1 - gr * u2;
  Jr[8] = 0.0f;
  Jr[9] = 0.0f;
  Jr[10] = 1.0f;
  Jr[11] = 0.0f;
  Jr[12] = 0.0f;
  Jr[13] = 0.0f;
  Jr[14] = 0.0f;
  Jr[15] = 1.0f;
}

/**
 * J_r^{-1}(xi) of Sim(3) (7x7, row-major, contiguous) for xi = [w, u, lambda]:
 * the Bernoulli series I + sum_{n=1}^{6} c_n ad(xi)^n, c_n = B_n^+ / n! = 1/2,
 * 1/12, 0, -1/720, 0, 1/30240, in blocks. With W = [w]_x, U = [u]_x and
 * M = W + lambda I, ad(xi) = [[W, 0, 0], [U, M, -u], [0, 0, 0]], and
 *   Block(0,0) = J_r^{-1} of SO(3): I + W / 2 + a2 W^2 (closed form);
 *   Block(1,1) = I + sum c_n M^n, M^n = a I + b W + c W^2 by the recurrence
 *                (a, b, c) <- (lambda a, lambda b + a - theta^2 c, lambda c + b)
 *                (W^3 = -theta^2 W);
 *   Block(1,0) = sum c_n B_n, B_1 = U, B_n = U W^{n-1} + M B_{n-1};
 *   Block(1,2) = -sum d_n M^n u, d_n = c_{n+1}.
 * Used by the batched ComputeJacobianRightInverseSim3 kernel and the Sim(3)
 * between factor.
 */
__device__ __forceinline__ void Sim3JrInv(const float *xi, float *J) {
  const float w[3] = {xi[0], xi[1], xi[2]};
  const float u[3] = {xi[3], xi[4], xi[5]};
  const float lam = xi[6];
  const float theta2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];

  if (theta2 + lam * lam < 1e-6f) {
    // First order: I + ad(xi) / 2.
    for (int i = 0; i < 49; ++i) J[i] = 0.0f;
    J[0] = 1.f;
    J[8] = 1.f;
    J[16] = 1.f;
    J[24] = 1.f;
    J[32] = 1.f;
    J[40] = 1.f;
    J[48] = 1.f;
    J[1] += -0.5f * w[2];
    J[2] += 0.5f * w[1];
    J[7] += 0.5f * w[2];
    J[9] += -0.5f * w[0];
    J[14] += -0.5f * w[1];
    J[15] += 0.5f * w[0];
    J[24] += 0.5f * lam;
    J[25] += -0.5f * w[2];
    J[26] += 0.5f * w[1];
    J[31] += 0.5f * w[2];
    J[32] += 0.5f * lam;
    J[33] += -0.5f * w[0];
    J[38] += -0.5f * w[1];
    J[39] += 0.5f * w[0];
    J[40] += 0.5f * lam;
    J[22] += -0.5f * u[2];  // row 3 of the 0.5 [u]_x block: [0, -u2, u1] / 2
    J[23] += 0.5f * u[1];
    J[28] += 0.5f * u[2];
    J[30] += -0.5f * u[0];
    J[35] += -0.5f * u[1];
    J[36] += 0.5f * u[0];
    J[27] = -0.5f * u[0];
    J[34] = -0.5f * u[1];
    J[41] = -0.5f * u[2];
    return;
  }

  const float theta = sqrtf(theta2);
  float a2;
  if (theta2 > 1e-6f) {
    const float st = sinf(theta), ct = cosf(theta);
    a2 = 1.0f / theta2 - (1.0f + ct) / (2.0f * theta * st);
  } else {
    a2 = 1.0f / 12.0f + theta2 / 720.0f;
  }

  float W[9], W2[9], U[9], UW[9], UW2[9];
  SkewMatrix(w, W, 3);
  SkewMatrix(u, U, 3);
  MatMul3x3(W, W, W2);
  MatMul3x3(U, W, UW);
  MatMul3x3(U, W2, UW2);

  const float wu_cross[3] = {w[1] * u[2] - w[2] * u[1], w[2] * u[0] - w[0] * u[2],
                             w[0] * u[1] - w[1] * u[0]};
  const float dot_wu = w[0] * u[0] + w[1] * u[1] + w[2] * u[2];
  const float W2u[3] = {w[0] * dot_wu - theta2 * u[0], w[1] * dot_wu - theta2 * u[1],
                        w[2] * dot_wu - theta2 * u[2]};

  constexpr float c1 = 0.5f, c2 = 1.0f / 12.0f, c4 = -1.0f / 720.0f, c6 = 1.0f / 30240.0f;

  // M^n = ma I + mb W + mc W^2 and B_n, accumulated into sum c_n M^n (sa, sb,
  // sc) and sum c_n B_n (SB).
  float ma = lam, mb = 1.0f, mc = 0.0f;
  float sa = 0.0f, sb = 0.0f, sc = 0.0f;
  float Bn[9], SB[9];
#pragma unroll
  for (int i = 0; i < 9; ++i) {
    Bn[i] = U[i];
    SB[i] = 0.0f;
  }
  auto accumulate = [&](float c) {
    sa += c * ma;
    sb += c * mb;
    sc += c * mc;
#pragma unroll
    for (int i = 0; i < 9; ++i) SB[i] += c * Bn[i];
  };
  // M^n from M^{n-1}, and B_n = U W^{n-1} + lambda B_{n-1} + W B_{n-1} with
  // U W^{n-1} = s X (X = UW or UW2).
  auto next = [&](const float *X, float s) {
    const float na = lam * ma, nb = lam * mb + ma - theta2 * mc, nc = lam * mc + mb;
    ma = na;
    mb = nb;
    mc = nc;
    float WB[9];
    MatMul3x3(W, Bn, WB);
#pragma unroll
    for (int i = 0; i < 9; ++i) Bn[i] = s * X[i] + lam * Bn[i] + WB[i];
  };
  accumulate(c1);  // n = 1
  next(UW, 1.0f);  // n = 2: U W
  accumulate(c2);
  next(UW2, 1.0f);    // n = 3: U W^2 (c_3 = 0)
  next(UW, -theta2);  // n = 4: U W^3 = -theta^2 U W
  accumulate(c4);
  next(UW2, -theta2);         // n = 5: U W^4 = -theta^2 U W^2 (c_5 = 0)
  next(UW, theta2 * theta2);  // n = 6: U W^5 = theta^4 U W
  accumulate(c6);

  for (int i = 0; i < 49; ++i) J[i] = 0.0f;
    // Block(0,0): J_r^{-1} of SO(3).
#pragma unroll
  for (int r = 0; r < 3; ++r) {
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      float val = 0.5f * W[r * 3 + c] + a2 * W2[r * 3 + c];
      if (r == c) val += 1.0f;
      J[r * 7 + c] = val;
    }
  }
  // Block(1,1): I + sa I + sb W + sc W^2.
#pragma unroll
  for (int r = 0; r < 3; ++r) {
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      float val = sb * W[r * 3 + c] + sc * W2[r * 3 + c];
      if (r == c) val += 1.0f + sa;
      J[(r + 3) * 7 + (c + 3)] = val;
    }
  }
  // Block(1,0): SB.
#pragma unroll
  for (int r = 0; r < 3; ++r) {
#pragma unroll
    for (int c = 0; c < 3; ++c) J[(r + 3) * 7 + c] = SB[r * 3 + c];
  }

  // Block(1,2): -sum d_n M^n u with d = (1/2, 1/12, 0, -1/720, 0, 1/30240) for
  // n = 0..5, M^n u = a u + b (w x u) + c W^2 u.
  float ma_s[6], mb_s[6], mc_s[6];
  ma_s[0] = 1.0f;
  mb_s[0] = 0.0f;
  mc_s[0] = 0.0f;
  ma_s[1] = lam;
  mb_s[1] = 1.0f;
  mc_s[1] = 0.0f;
#pragma unroll
  for (int n = 1; n < 5; ++n) {
    ma_s[n + 1] = lam * ma_s[n];
    mb_s[n + 1] = lam * mb_s[n] + ma_s[n] - theta2 * mc_s[n];
    mc_s[n + 1] = lam * mc_s[n] + mb_s[n];
  }
  const float sd_a = c1 * ma_s[0] + c2 * ma_s[1] + c4 * ma_s[3] + c6 * ma_s[5];
  const float sd_b = c1 * mb_s[0] + c2 * mb_s[1] + c4 * mb_s[3] + c6 * mb_s[5];
  const float sd_c = c1 * mc_s[0] + c2 * mc_s[1] + c4 * mc_s[3] + c6 * mc_s[5];
#pragma unroll
  for (int i = 0; i < 3; ++i)
    J[(3 + i) * 7 + 6] = -(sd_a * u[i] + sd_b * wu_cross[i] + sd_c * W2u[i]);
  J[48] = 1.0f;
}

/**
 * Log of Sim(2): T = [s R t; 0 0 1/s] -> tangent [u_x, u_y, θ, λ] (θ = atan2, λ = log s,
 * u = V(θ, λ)⁻¹ t with V from Sim2VCoefficients; u = t if V is singular).
 */
__device__ inline void LogSim2(const float *T, float *xi) {
  float c = T[0];
  float s = T[3];
  float tx = T[2];
  float ty = T[5];
  float inv_s = T[8];

  float theta = atan2f(s, c);
  float scale = 1.0f / inv_s;
  float lambda = logf(scale);

  float X, thetaY;
  Sim2VCoefficients(theta, lambda, &X, &thetaY);

  float det = X * X + thetaY * thetaY;
  float ux, uy;
  if (det > 1e-10f) {
    float inv_det = 1.0f / det;
    ux = (X * tx + thetaY * ty) * inv_det;
    uy = (-thetaY * tx + X * ty) * inv_det;
  } else {
    ux = tx;
    uy = ty;
  }

  xi[0] = ux;
  xi[1] = uy;
  xi[2] = theta;
  xi[3] = lambda;
}

/**
 * Log of Sim(3): T = [R t; 0 1/s] (contiguous 4x4) -> tangent [w, u, λ]: w = Log_SO3(R) (accurate
 * at every angle, half-turns included), λ = log s, u = V⁻¹ t with V = diag I + Q [w]x + R_c w wᵀ
 * (Sim3VCoefficients); u = t if V is singular.
 */
__device__ inline void LogSim3(const float *T, float *xi) {
  float R[9] = {T[0], T[1], T[2], T[4], T[5], T[6], T[8], T[9], T[10]};
  float t[3] = {T[3], T[7], T[11]};
  float inv_s = T[15];
  float s_val = 1.0f / inv_s;
  float lambda = logf(s_val);

  // The shared rotation log: R - R^T vanishes at a half-turn, so the axis
  // cannot come from the skew part alone (|w| = theta, 0 <= theta <= pi).
  float w[3];
  LogSO3(R, 3, w);
  const float theta2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];

  float A1, A2, P_c, Q_c, R_c;
  Sim3VCoefficients(theta2, lambda, &A1, &A2, &P_c, &Q_c, &R_c);

  float diag = P_c - R_c * theta2;
  float V[9], W_mat[9];
  SkewMatrix(w, W_mat, 3);
#pragma unroll
  for (int i = 0; i < 3; ++i) {
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      int ij = i * 3 + j;
      V[ij] = R_c * w[i] * w[j] + Q_c * W_mat[ij];
      if (i == j) {
        V[ij] += diag;
      }
    }
  }

  float Vinv[9];
  if (!Inverse3x3(V, Vinv)) {
    xi[0] = w[0];
    xi[1] = w[1];
    xi[2] = w[2];
    xi[3] = t[0];
    xi[4] = t[1];
    xi[5] = t[2];
    xi[6] = lambda;
    return;
  }
  float u[3];
  MatVec3x3(Vinv, t, u);

  xi[0] = w[0];
  xi[1] = w[1];
  xi[2] = w[2];
  xi[3] = u[0];
  xi[4] = u[1];
  xi[5] = u[2];
  xi[6] = lambda;
}

}  // namespace lie
}  // namespace cunlsdx
