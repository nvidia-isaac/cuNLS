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
 * @file between.cuh
 * @brief Between factors, r = Log(Δ L⁻¹ R) for two states L, R and a measured
 * relative element Δ (SO(2), SO(3): r = Log(Lᵀ R Δ); vectors: r = l - r - δ). Per item: the
 * error E of each Lie group (the caller then takes r = Log(E) with cunlsdx/lie/), the
 * Jacobian of one item from its residual, and the whole residual and Jacobian of the vector
 * between factor. Device code only: compiles with NVRTC.
 *
 * Layouts: states and measurements row-major (SO(2) 2 x 2, SO(3) 3 x 3, SE(2) and Sim(2) 3 x 3,
 * SE(3), Sim(3) and SL(4) 4 x 4; Sim(n) = [R t; 0 1/s]). Item t reads L = state_pointers[2t],
 * R = state_pointers[2t + 1]; Jacobian columns [L, R], right perturbation X Exp(δ).
 */

#pragma once

#include "cunlsdx/core/items.h"
#include "cunlsdx/lie/lie.cuh"

namespace cunlsdx {
namespace factor {

/**
 * Vector between, one item: r = l - r - δ (dim floats), J = [I, -I] (dim x 2 dim). Either output
 * may be null.
 */
__device__ __forceinline__ void VectorBetweenLinearize(const float *left, const float *right,
                                                       const float *d, int dim, float *r,
                                                       float *J) {
  if (r != nullptr) {
    for (int i = 0; i < dim; ++i) r[i] = left[i] - right[i] - d[i];
  }
  if (J != nullptr) {
    for (int i = 0; i < dim; ++i) {
      for (int c = 0; c < 2 * dim; ++c) {
        J[i * (2 * dim) + c] = c == i ? 1.f : (c == dim + i ? -1.f : 0.f);
      }
    }
  }
}

/** VectorBetweenLinearize of item t of `items` (FactorItems layout; Jacobian if requested). */
__device__ __forceinline__ void VectorBetweenItem(const FactorItems &items, int t,
                                                  const float *deltas, int dim) {
  VectorBetweenLinearize(items.state_pointers[2 * t], items.state_pointers[2 * t + 1],
                         deltas + items.Factor(t) * dim, dim, items.residuals + t * dim,
                         items.jacobians != nullptr
                             ? items.jacobians + static_cast<long long>(t) * dim * 2 * dim
                             : nullptr);
}

/** SO(2) error E = (Lᵀ R) Δ (2 x 2), into `out` (4 floats). */
__device__ __forceinline__ void SO2BetweenError(const float *L, const float *R, const float *D,
                                                float *out) {
  // L^T * R  (L is orthogonal 2x2)
  const float l0 = L[0], l1 = L[1], l2 = L[2], l3 = L[3];
  const float r0 = R[0], r1 = R[1], r2 = R[2], r3 = R[3];

  const float m0 = l0 * r0 + l2 * r2;
  const float m1 = l0 * r1 + l2 * r3;
  const float m2 = l1 * r0 + l3 * r2;
  const float m3 = l1 * r1 + l3 * r3;

  // (L^T*R) * Delta
  const float d0 = D[0], d1 = D[1], d2 = D[2], d3 = D[3];
  out[0] = m0 * d0 + m1 * d2;
  out[1] = m0 * d1 + m1 * d3;
  out[2] = m2 * d0 + m3 * d2;
  out[3] = m2 * d1 + m3 * d3;
}

/**
 * SO(2) Jacobian of item t: [-1, 1] (SO(2) is abelian: J_l⁻¹ = J_r⁻¹ = Ad(Δ) = 1), into the
 * item's 1 x 2 block of `jacobians`.
 */
__device__ __forceinline__ void SO2BetweenJacobianItem(float *jacobians, int t) {
  float *J = jacobians + t * 2;
  J[0] = -1.f;
  J[1] = 1.f;
}

/** SO(3) error E = (Lᵀ R) Δ (3 x 3), into `out` (9 floats). Fully unrolled, 54 FMAs. */
__device__ __forceinline__ void SO3BetweenError(const float *L, const float *R, const float *D,
                                                float *out) {
  const float l0 = L[0], l1 = L[1], l2 = L[2];
  const float l3 = L[3], l4 = L[4], l5 = L[5];
  const float l6 = L[6], l7 = L[7], l8 = L[8];

  const float r0 = R[0], r1 = R[1], r2 = R[2];
  const float r3 = R[3], r4 = R[4], r5 = R[5];
  const float r6 = R[6], r7 = R[7], r8 = R[8];

  // temp = L^T * R  (27 FMAs, all in registers)
  const float m0 = l0 * r0 + l3 * r3 + l6 * r6;
  const float m1 = l0 * r1 + l3 * r4 + l6 * r7;
  const float m2 = l0 * r2 + l3 * r5 + l6 * r8;
  const float m3 = l1 * r0 + l4 * r3 + l7 * r6;
  const float m4 = l1 * r1 + l4 * r4 + l7 * r7;
  const float m5 = l1 * r2 + l4 * r5 + l7 * r8;
  const float m6 = l2 * r0 + l5 * r3 + l8 * r6;
  const float m7 = l2 * r1 + l5 * r4 + l8 * r7;
  const float m8 = l2 * r2 + l5 * r5 + l8 * r8;

  const float d0 = D[0], d1 = D[1], d2 = D[2];
  const float d3 = D[3], d4 = D[4], d5 = D[5];
  const float d6 = D[6], d7 = D[7], d8 = D[8];

  // error = temp * D  (27 FMAs)
  out[0] = m0 * d0 + m1 * d3 + m2 * d6;
  out[1] = m0 * d1 + m1 * d4 + m2 * d7;
  out[2] = m0 * d2 + m1 * d5 + m2 * d8;
  out[3] = m3 * d0 + m4 * d3 + m5 * d6;
  out[4] = m3 * d1 + m4 * d4 + m5 * d7;
  out[5] = m3 * d2 + m4 * d5 + m5 * d8;
  out[6] = m6 * d0 + m7 * d3 + m8 * d6;
  out[7] = m6 * d1 + m7 * d4 + m8 * d7;
  out[8] = m6 * d2 + m7 * d5 + m8 * d8;
}

/**
 * SO(3) between Jacobian J (3 x 6, row-major) from the residual r = Log(Lᵀ R Δ) and the
 * measurement Δ (9 floats): [-J_l⁻¹(r) | J_r⁻¹(r) Δᵀ].
 *
 * Right perturbation: E' = Exp(-ε_l) E for L, and E' = E Exp(Δᵀ ε_r) for R (the perturbation
 * passes through Δ via Ad(Δᵀ) = Δᵀ).
 */
__device__ __forceinline__ void SO3BetweenJacobian(const float *r, const float *D, float *J) {
  float phi[3] = {r[0], r[1], r[2]};

  // Left block: -J_l_inv(phi)  (right-perturbation retraction; no D factor)
  float jl[9], h, k;
  lie::SO3JacobianLeftInverseCoefficients(phi, &h, &k);
#pragma unroll
  for (int row = 0; row < 3; ++row) {
    lie::SO3JacobianLeftInverseRow(phi, h, k, row, &jl[row * 3]);
  }
#pragma unroll
  for (int row = 0; row < 3; ++row) {
    J[row * 6 + 0] = -jl[row * 3 + 0];
    J[row * 6 + 1] = -jl[row * 3 + 1];
    J[row * 6 + 2] = -jl[row * 3 + 2];
  }

  // Right block: J_r_inv(phi) * D^T,  J_r_inv(phi) = J_l_inv(-phi)
  const float neg_phi[3] = {-phi[0], -phi[1], -phi[2]};
  float jr[9];
  // Equal to the coefficients of phi (even in phi); recomputed so h, k need not
  // stay live across the left block (fewer registers).
  lie::SO3JacobianLeftInverseCoefficients(neg_phi, &h, &k);
#pragma unroll
  for (int row = 0; row < 3; ++row) {
    lie::SO3JacobianLeftInverseRow(neg_phi, h, k, row, &jr[row * 3]);
  }
#pragma unroll
  for (int row = 0; row < 3; ++row) {
    float a0 = jr[row * 3 + 0], a1 = jr[row * 3 + 1], a2 = jr[row * 3 + 2];
    J[row * 6 + 3] = a0 * D[0] + a1 * D[1] + a2 * D[2];
    J[row * 6 + 4] = a0 * D[3] + a1 * D[4] + a2 * D[5];
    J[row * 6 + 5] = a0 * D[6] + a1 * D[7] + a2 * D[8];
  }
}

/**
 * SO3BetweenJacobian of item t of `items`: reads residuals[3t..] and the measurement of
 * items.Factor(t) in `deltas` (9 floats each), writes jacobians[18t..].
 */
__device__ __forceinline__ void SO3BetweenJacobianItem(const FactorItems &items, int t,
                                                       const float *residuals, const float *deltas,
                                                       float *jacobians) {
  SO3BetweenJacobian(residuals + t * 3, deltas + items.Factor(t) * 9, jacobians + t * 18);
}

/** SE(2) error E = Δ L⁻¹ R (3 x 3, last row [0 0 1]), into `out` (9 floats). */
__device__ __forceinline__ void SE2BetweenError(const float *L, const float *R, const float *D,
                                                float *out) {
  // L: [[c,-s,tx],[s,c,ty],[0,0,1]]
  const float lc = L[0], ls = L[3], ltx = L[2], lty = L[5];

  // L_inv: [[c,s,-c*tx-s*ty],[-s,c,s*tx-c*ty],[0,0,1]]
  const float i02 = -(lc * ltx + ls * lty);
  const float i12 = ls * ltx - lc * lty;

  // R active part
  const float r00 = R[0], r01 = R[1], r02 = R[2];
  const float r10 = R[3], r11 = R[4], r12 = R[5];

  // temp = L_inv * R (3x3, last row [0 0 1])
  const float t00 = lc * r00 + ls * r10;
  const float t01 = lc * r01 + ls * r11;
  const float t02 = lc * r02 + ls * r12 + i02;
  const float t10 = -ls * r00 + lc * r10;
  const float t11 = -ls * r01 + lc * r11;
  const float t12 = -ls * r02 + lc * r12 + i12;

  // error = D * temp (row-major)
  const float d00 = D[0], d01 = D[1], d02 = D[2];
  const float d10 = D[3], d11 = D[4], d12 = D[5];
  out[0] = d00 * t00 + d01 * t10;
  out[1] = d00 * t01 + d01 * t11;
  out[2] = d00 * t02 + d01 * t12 + d02;
  out[3] = d10 * t00 + d11 * t10;
  out[4] = d10 * t01 + d11 * t11;
  out[5] = d10 * t02 + d11 * t12 + d12;
  out[6] = 0.0f;
  out[7] = 0.0f;
  out[8] = 1.0f;
}

/**
 * SE(2) between Jacobian (3 x 6) from its residual r = Log(Δ L⁻¹ R):
 * [-J_l⁻¹(r) Ad(Δ) | J_r⁻¹(r)], with Ad([[c,-s,tx],[s,c,ty],[0,0,1]]) =
 * [[c,-s,ty],[s,c,-tx],[0,0,1]] and J_l⁻¹(ξ) = J_r⁻¹(-ξ). r: 3 floats, Δ: 9, J: 3 x 6.
 */
__device__ __forceinline__ void SE2BetweenJacobian(const float *r, const float *D, float *J) {
  float v1 = r[0], v2 = r[1], alpha = r[2];

  // Read Delta transform: [[c,-s,tx],[s,c,ty],[0,0,1]] (row-major)
  float dc = D[0], ds = D[3], dtx = D[2], dty = D[5];

  // J_r^{-1}(r) and J_l^{-1}(r) = J_r^{-1}(-r)
  float Jl[9], Jr[9];
  lie::SE2JrInv(v1, v2, alpha, Jr);
  lie::SE2JrInv(-v1, -v2, -alpha, Jl);

  // H_left = -J_l^{-1} * Ad(Delta)
  // Ad(Delta) = [[dc, -ds, dty], [ds, dc, -dtx], [0, 0, 1]]

#pragma unroll
  for (int i = 0; i < 3; ++i) {
    float a = Jl[i * 3 + 0];
    float b = Jl[i * 3 + 1];
    float c = Jl[i * 3 + 2];
    J[i * 6 + 0] = -(a * dc + b * ds);
    J[i * 6 + 1] = -(a * (-ds) + b * dc);
    J[i * 6 + 2] = -(a * dty + b * (-dtx) + c);
  }

  // H_right = J_r^{-1}(r)
#pragma unroll
  for (int i = 0; i < 3; ++i) {
    J[i * 6 + 3] = Jr[i * 3 + 0];
    J[i * 6 + 4] = Jr[i * 3 + 1];
    J[i * 6 + 5] = Jr[i * 3 + 2];
  }
}

/**
 * SE2BetweenJacobian of item t of `items`: reads residuals[3t..] and the measurement of
 * items.Factor(t) in `deltas` (9 floats each), writes jacobians[18t..].
 */
__device__ __forceinline__ void SE2BetweenJacobianItem(const FactorItems &items, int t,
                                                       const float *residuals, const float *deltas,
                                                       float *jacobians) {
  SE2BetweenJacobian(residuals + t * 3, deltas + items.Factor(t) * 9, jacobians + t * 18);
}

/**
 * SE(3) error E = Δ L⁻¹ R (4 x 4, last row [0 0 0 1]), into `out` (16 floats). Exploits the
 * SE(3) structure: ~78 FMAs instead of 128.
 */
__device__ __forceinline__ void SE3BetweenError(const float *L, const float *R, const float *D,
                                                float *out) {
  // Load L rotation (3x3) and translation (3x1)
  const float l00 = L[0], l01 = L[1], l02 = L[2], l03 = L[3];
  const float l10 = L[4], l11 = L[5], l12 = L[6], l13 = L[7];
  const float l20 = L[8], l21 = L[9], l22 = L[10], l23 = L[11];

  // L_inv rotation = L_rot^T (transpose), L_inv translation = -L_rot^T * L_t
  // i00 = l00, i01 = l10, i02 = l20  (transposed)
  // i10 = l01, i11 = l11, i12 = l21
  // i20 = l02, i21 = l12, i22 = l22
  const float i03 = -(l00 * l03 + l10 * l13 + l20 * l23);
  const float i13 = -(l01 * l03 + l11 * l13 + l21 * l23);
  const float i23 = -(l02 * l03 + l12 * l13 + l22 * l23);

  // Load R (3x4 active part)
  const float r00 = R[0], r01 = R[1], r02 = R[2], r03 = R[3];
  const float r10 = R[4], r11 = R[5], r12 = R[6], r13 = R[7];
  const float r20 = R[8], r21 = R[9], r22 = R[10], r23 = R[11];

  // temp = L_inv * R  (only compute 3x4 active part; row 3 = [0 0 0 1])
  // Using transposed L indices directly
  const float t00 = l00 * r00 + l10 * r10 + l20 * r20;
  const float t01 = l00 * r01 + l10 * r11 + l20 * r21;
  const float t02 = l00 * r02 + l10 * r12 + l20 * r22;
  const float t03 = l00 * r03 + l10 * r13 + l20 * r23 + i03;

  const float t10 = l01 * r00 + l11 * r10 + l21 * r20;
  const float t11 = l01 * r01 + l11 * r11 + l21 * r21;
  const float t12 = l01 * r02 + l11 * r12 + l21 * r22;
  const float t13 = l01 * r03 + l11 * r13 + l21 * r23 + i13;

  const float t20 = l02 * r00 + l12 * r10 + l22 * r20;
  const float t21 = l02 * r01 + l12 * r11 + l22 * r21;
  const float t22 = l02 * r02 + l12 * r12 + l22 * r22;
  const float t23 = l02 * r03 + l12 * r13 + l22 * r23 + i23;

  // Load D (3x4 active part)
  const float d00 = D[0], d01 = D[1], d02 = D[2], d03 = D[3];
  const float d10 = D[4], d11 = D[5], d12 = D[6], d13 = D[7];
  const float d20 = D[8], d21 = D[9], d22 = D[10], d23 = D[11];

  // error = D * temp  (only compute 3x4 active part; row 3 = [0 0 0 1])
  out[0] = d00 * t00 + d01 * t10 + d02 * t20;
  out[1] = d00 * t01 + d01 * t11 + d02 * t21;
  out[2] = d00 * t02 + d01 * t12 + d02 * t22;
  out[3] = d00 * t03 + d01 * t13 + d02 * t23 + d03;

  out[4] = d10 * t00 + d11 * t10 + d12 * t20;
  out[5] = d10 * t01 + d11 * t11 + d12 * t21;
  out[6] = d10 * t02 + d11 * t12 + d12 * t22;
  out[7] = d10 * t03 + d11 * t13 + d12 * t23 + d13;

  out[8] = d20 * t00 + d21 * t10 + d22 * t20;
  out[9] = d20 * t01 + d21 * t11 + d22 * t21;
  out[10] = d20 * t02 + d21 * t12 + d22 * t22;
  out[11] = d20 * t03 + d21 * t13 + d22 * t23 + d23;

  out[12] = 0.0f;
  out[13] = 0.0f;
  out[14] = 0.0f;
  out[15] = 1.0f;
}

/**
 * Sim(2) error E = Δ L⁻¹ R (3 x 3), into `out` (9 floats). L is inverted in registers
 * (lie::InverseSim2); fully unrolled.
 */
__device__ __forceinline__ void Sim2BetweenError(const float *L, const float *R, const float *D,
                                                 float *out) {
  float I[9];  // L^{-1}
  lie::InverseSim2(L, I);

  const float i0 = I[0], i1 = I[1], i2 = I[2];
  const float i3 = I[3], i4 = I[4], i5 = I[5];
  const float i6 = I[6], i7 = I[7], i8 = I[8];

  const float r0 = R[0], r1 = R[1], r2 = R[2];
  const float r3 = R[3], r4 = R[4], r5 = R[5];
  const float r6 = R[6], r7 = R[7], r8 = R[8];

  // temp = L_inv * R  (full 3x3, 27 FMAs)
  const float t00 = i0 * r0 + i1 * r3 + i2 * r6;
  const float t01 = i0 * r1 + i1 * r4 + i2 * r7;
  const float t02 = i0 * r2 + i1 * r5 + i2 * r8;
  const float t10 = i3 * r0 + i4 * r3 + i5 * r6;
  const float t11 = i3 * r1 + i4 * r4 + i5 * r7;
  const float t12 = i3 * r2 + i4 * r5 + i5 * r8;
  const float t20 = i6 * r0 + i7 * r3 + i8 * r6;
  const float t21 = i6 * r1 + i7 * r4 + i8 * r7;
  const float t22 = i6 * r2 + i7 * r5 + i8 * r8;

  // error = D * temp  (full 3x3, 27 FMAs)
  const float d0 = D[0], d1 = D[1], d2 = D[2];
  const float d3 = D[3], d4 = D[4], d5 = D[5];
  const float d6 = D[6], d7 = D[7], d8 = D[8];

  out[0] = d0 * t00 + d1 * t10 + d2 * t20;
  out[1] = d0 * t01 + d1 * t11 + d2 * t21;
  out[2] = d0 * t02 + d1 * t12 + d2 * t22;
  out[3] = d3 * t00 + d4 * t10 + d5 * t20;
  out[4] = d3 * t01 + d4 * t11 + d5 * t21;
  out[5] = d3 * t02 + d4 * t12 + d5 * t22;
  out[6] = d6 * t00 + d7 * t10 + d8 * t20;
  out[7] = d6 * t01 + d7 * t11 + d8 * t21;
  out[8] = d6 * t02 + d7 * t12 + d8 * t22;
}

/**
 * Sim(2) between Jacobian (4 x 8) from its residual r = Log(Δ L⁻¹ R), tangent [u1, u2, w, λ]:
 * [-J_l⁻¹(r) Ad(Δ) | J_r⁻¹(r)], with J_l⁻¹(ξ) = J_r⁻¹(-ξ) and the Sim(2) adjoint
 * Ad = [[s R, s [t_y, -t_x]ᵀ, s [-t_x, -t_y]ᵀ], [0 0 1 0], [0 0 0 1]]. r: 4 floats, Δ: 9, J: 4 x 8.
 */
__device__ __forceinline__ void Sim2BetweenJacobian(const float *r, const float *D, float *J) {
  float u1 = r[0], u2 = r[1], w = r[2], lam = r[3];

  float dc = D[0], ds = D[3], dtx = D[2], dty = D[5];
  float scale = 1.0f / D[8];

  // Ad(Delta) -- sparse: rows 2,3 are [0,0,1,0] and [0,0,0,1]
  float a00 = scale * dc, a01 = -scale * ds;
  float a02 = scale * dty, a03 = -scale * dtx;
  float a10 = scale * ds, a11 = scale * dc;
  float a12 = -scale * dtx, a13 = -scale * dty;

  // Compute Jr and Jl in one pass: Jr = J_r^{-1}(r), Jl = J_r^{-1}(-r)
  float Jr[16];
  lie::Sim2JrInv(u1, u2, w, lam, Jr);

  float Jl[16];
  lie::Sim2JrInv(-u1, -u2, -w, -lam, Jl);

  // H_left = -(Jl * Ad), exploit Ad sparsity: Ad rows 2-3 = identity rows
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float l0 = Jl[i * 4], l1 = Jl[i * 4 + 1], l2 = Jl[i * 4 + 2], l3 = Jl[i * 4 + 3];
    J[i * 8 + 0] = -(l0 * a00 + l1 * a10);
    J[i * 8 + 1] = -(l0 * a01 + l1 * a11);
    J[i * 8 + 2] = -(l0 * a02 + l1 * a12 + l2);
    J[i * 8 + 3] = -(l0 * a03 + l1 * a13 + l3);
  }

  // H_right = Jr
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    J[i * 8 + 4] = Jr[i * 4];
    J[i * 8 + 5] = Jr[i * 4 + 1];
    J[i * 8 + 6] = Jr[i * 4 + 2];
    J[i * 8 + 7] = Jr[i * 4 + 3];
  }
}

/**
 * Sim2BetweenJacobian of item t of `items`: reads residuals[4t..] and the measurement of
 * items.Factor(t) in `deltas` (9 floats each), writes jacobians[32t..].
 */
__device__ __forceinline__ void Sim2BetweenJacobianItem(const FactorItems &items, int t,
                                                        const float *residuals, const float *deltas,
                                                        float *jacobians) {
  Sim2BetweenJacobian(residuals + t * 4, deltas + items.Factor(t) * 9, jacobians + t * 32);
}

/** Sim(3) error E = Δ L⁻¹ R (4 x 4, L = [R t; 0 1/s]), into `out` (16 floats). */
__device__ __forceinline__ void Sim3BetweenError(const float *L, const float *R, const float *D,
                                                 float *out) {
  // Load L: 4x4, bottom-right = 1/s
  const float l00 = L[0], l01 = L[1], l02 = L[2], l03 = L[3];
  const float l10 = L[4], l11 = L[5], l12 = L[6], l13 = L[7];
  const float l20 = L[8], l21 = L[9], l22 = L[10], l23 = L[11];
  const float l_inv_s = L[15];
  const float s = 1.0f / l_inv_s;

  // L = [R t; 0 1/s]  =>  L^{-1} = [R^T, -s*R^T*t; 0, s]
  const float i00 = l00, i01 = l10, i02 = l20;
  const float i10 = l01, i11 = l11, i12 = l21;
  const float i20 = l02, i21 = l12, i22 = l22;
  const float i03 = -s * (i00 * l03 + i01 * l13 + i02 * l23);
  const float i13 = -s * (i10 * l03 + i11 * l13 + i12 * l23);
  const float i23 = -s * (i20 * l03 + i21 * l13 + i22 * l23);
  const float i33 = s;

  // Load R
  const float r0 = R[0], r1 = R[1], r2 = R[2], r3 = R[3];
  const float r4 = R[4], r5 = R[5], r6 = R[6], r7 = R[7];
  const float r8 = R[8], r9 = R[9], r10 = R[10], r11 = R[11];
  const float r12 = R[12], r13 = R[13], r14 = R[14], r15 = R[15];

  // temp = L^{-1} * R  (full 4x4)
  const float t00 = i00 * r0 + i01 * r4 + i02 * r8 + i03 * r12;
  const float t01 = i00 * r1 + i01 * r5 + i02 * r9 + i03 * r13;
  const float t02 = i00 * r2 + i01 * r6 + i02 * r10 + i03 * r14;
  const float t03 = i00 * r3 + i01 * r7 + i02 * r11 + i03 * r15;
  const float t10 = i10 * r0 + i11 * r4 + i12 * r8 + i13 * r12;
  const float t11 = i10 * r1 + i11 * r5 + i12 * r9 + i13 * r13;
  const float t12 = i10 * r2 + i11 * r6 + i12 * r10 + i13 * r14;
  const float t13 = i10 * r3 + i11 * r7 + i12 * r11 + i13 * r15;
  const float t20 = i20 * r0 + i21 * r4 + i22 * r8 + i23 * r12;
  const float t21 = i20 * r1 + i21 * r5 + i22 * r9 + i23 * r13;
  const float t22 = i20 * r2 + i21 * r6 + i22 * r10 + i23 * r14;
  const float t23 = i20 * r3 + i21 * r7 + i22 * r11 + i23 * r15;
  const float t30 = i33 * r12;
  const float t31 = i33 * r13;
  const float t32 = i33 * r14;
  const float t33 = i33 * r15;

  // error = D * temp  (row-major)
  const float d0 = D[0], d1 = D[1], d2 = D[2], d3 = D[3];
  const float d4 = D[4], d5 = D[5], d6 = D[6], d7 = D[7];
  const float d8 = D[8], d9 = D[9], d10 = D[10], d11 = D[11];
  const float d12 = D[12], d13 = D[13], d14 = D[14], d15 = D[15];

  out[0] = d0 * t00 + d1 * t10 + d2 * t20 + d3 * t30;
  out[1] = d0 * t01 + d1 * t11 + d2 * t21 + d3 * t31;
  out[2] = d0 * t02 + d1 * t12 + d2 * t22 + d3 * t32;
  out[3] = d0 * t03 + d1 * t13 + d2 * t23 + d3 * t33;
  out[4] = d4 * t00 + d5 * t10 + d6 * t20 + d7 * t30;
  out[5] = d4 * t01 + d5 * t11 + d6 * t21 + d7 * t31;
  out[6] = d4 * t02 + d5 * t12 + d6 * t22 + d7 * t32;
  out[7] = d4 * t03 + d5 * t13 + d6 * t23 + d7 * t33;
  out[8] = d8 * t00 + d9 * t10 + d10 * t20 + d11 * t30;
  out[9] = d8 * t01 + d9 * t11 + d10 * t21 + d11 * t31;
  out[10] = d8 * t02 + d9 * t12 + d10 * t22 + d11 * t32;
  out[11] = d8 * t03 + d9 * t13 + d10 * t23 + d11 * t33;
  out[12] = d12 * t00 + d13 * t10 + d14 * t20 + d15 * t30;
  out[13] = d12 * t01 + d13 * t11 + d14 * t21 + d15 * t31;
  out[14] = d12 * t02 + d13 * t12 + d14 * t22 + d15 * t32;
  out[15] = d12 * t03 + d13 * t13 + d14 * t23 + d15 * t33;
}

/**
 * Sim(3) between Jacobian (7 x 14) from the residual r = Log(Δ L⁻¹ R) and Δ (16 floats):
 * [-J_r⁻¹(-r) Ad(Δ) | J_r⁻¹(r)].
 */
__device__ __forceinline__ void Sim3BetweenJacobian(const float *r, const float *D, float *J) {
  constexpr int kPitch = 14;

  // Compute J_r^{-1}(r) for right block
  float Jr[49];
  lie::Sim3JrInv(r, Jr);

  // Compute J_r^{-1}(-r) = J_l^{-1}(r) for left block
  float neg_r[7];
#pragma unroll
  for (int i = 0; i < 7; ++i) neg_r[i] = -r[i];
  float Jl[49];
  lie::Sim3JrInv(neg_r, Jl);

  // Ad(Delta) 7x7, derived from the measurement in place (nothing cached)
  float Ad[49];
  lie::AdjointSim3(D, Ad);

  float *out = J;

  // Write both blocks row by row
#pragma unroll
  for (int row = 0; row < 7; ++row) {
    // Left block: -(Jl * Ad)[row][col] = -sum_k Jl[row][k] * Ad[k][col]
#pragma unroll
    for (int col = 0; col < 7; ++col) {
      float s = 0.0f;
#pragma unroll
      for (int k = 0; k < 7; ++k) {
        s += Jl[row * 7 + k] * Ad[k * 7 + col];
      }
      out[row * kPitch + col] = -s;
    }
    // Right block: Jr[row][col]
#pragma unroll
    for (int col = 0; col < 7; ++col) {
      out[row * kPitch + 7 + col] = Jr[row * 7 + col];
    }
  }
}

/**
 * Sim3BetweenJacobian of item t of `items`: reads residuals[7t..] and the measurement of
 * items.Factor(t) in `deltas` (16 floats each), writes jacobians[98t..].
 */
__device__ __forceinline__ void Sim3BetweenJacobianItem(const FactorItems &items, int t,
                                                        const float *residuals, const float *deltas,
                                                        float *jacobians) {
  Sim3BetweenJacobian(residuals + t * 7, deltas + items.Factor(t) * 16, jacobians + t * 98);
}

/**
 * SL(4) error E = Δ L⁻¹ R (4 x 4; a singular L gives a zero inverse), into `out` (16 floats).
 * L is loaded and inverted in registers (lie::Inv4).
 */
__device__ __forceinline__ void SL4BetweenError(const float *Lp, const float *R, const float *D,
                                                float *out) {
  float L[16], I[16];
#pragma unroll
  for (int k = 0; k < 16; ++k) L[k] = Lp[k];
  if (!lie::Inv4(L, I)) {
#pragma unroll
    for (int k = 0; k < 16; ++k) I[k] = 0.f;
  }

  // temp = I * R  (full 4x4)
  float t[16];
  const float i0 = I[0], i1 = I[1], i2 = I[2], i3 = I[3];
  const float i4 = I[4], i5 = I[5], i6 = I[6], i7 = I[7];
  const float i8 = I[8], i9 = I[9], i10 = I[10], i11 = I[11];
  const float i12 = I[12], i13 = I[13], i14 = I[14], i15 = I[15];

  const float r0 = R[0], r1 = R[1], r2 = R[2], r3 = R[3];
  const float r4 = R[4], r5 = R[5], r6 = R[6], r7 = R[7];
  const float r8 = R[8], r9 = R[9], r10 = R[10], r11 = R[11];
  const float r12 = R[12], r13 = R[13], r14 = R[14], r15 = R[15];

  t[0] = i0 * r0 + i1 * r4 + i2 * r8 + i3 * r12;
  t[1] = i0 * r1 + i1 * r5 + i2 * r9 + i3 * r13;
  t[2] = i0 * r2 + i1 * r6 + i2 * r10 + i3 * r14;
  t[3] = i0 * r3 + i1 * r7 + i2 * r11 + i3 * r15;
  t[4] = i4 * r0 + i5 * r4 + i6 * r8 + i7 * r12;
  t[5] = i4 * r1 + i5 * r5 + i6 * r9 + i7 * r13;
  t[6] = i4 * r2 + i5 * r6 + i6 * r10 + i7 * r14;
  t[7] = i4 * r3 + i5 * r7 + i6 * r11 + i7 * r15;
  t[8] = i8 * r0 + i9 * r4 + i10 * r8 + i11 * r12;
  t[9] = i8 * r1 + i9 * r5 + i10 * r9 + i11 * r13;
  t[10] = i8 * r2 + i9 * r6 + i10 * r10 + i11 * r14;
  t[11] = i8 * r3 + i9 * r7 + i10 * r11 + i11 * r15;
  t[12] = i12 * r0 + i13 * r4 + i14 * r8 + i15 * r12;
  t[13] = i12 * r1 + i13 * r5 + i14 * r9 + i15 * r13;
  t[14] = i12 * r2 + i13 * r6 + i14 * r10 + i15 * r14;
  t[15] = i12 * r3 + i13 * r7 + i14 * r11 + i15 * r15;

  // error = D * temp  (row-major: D_row * temp_row)
  const float d0 = D[0], d1 = D[1], d2 = D[2], d3 = D[3];
  const float d4 = D[4], d5 = D[5], d6 = D[6], d7 = D[7];
  const float d8 = D[8], d9 = D[9], d10 = D[10], d11 = D[11];
  const float d12 = D[12], d13 = D[13], d14 = D[14], d15 = D[15];

  out[0] = d0 * t[0] + d1 * t[4] + d2 * t[8] + d3 * t[12];
  out[1] = d0 * t[1] + d1 * t[5] + d2 * t[9] + d3 * t[13];
  out[2] = d0 * t[2] + d1 * t[6] + d2 * t[10] + d3 * t[14];
  out[3] = d0 * t[3] + d1 * t[7] + d2 * t[11] + d3 * t[15];
  out[4] = d4 * t[0] + d5 * t[4] + d6 * t[8] + d7 * t[12];
  out[5] = d4 * t[1] + d5 * t[5] + d6 * t[9] + d7 * t[13];
  out[6] = d4 * t[2] + d5 * t[6] + d6 * t[10] + d7 * t[14];
  out[7] = d4 * t[3] + d5 * t[7] + d6 * t[11] + d7 * t[15];
  out[8] = d8 * t[0] + d9 * t[4] + d10 * t[8] + d11 * t[12];
  out[9] = d8 * t[1] + d9 * t[5] + d10 * t[9] + d11 * t[13];
  out[10] = d8 * t[2] + d9 * t[6] + d10 * t[10] + d11 * t[14];
  out[11] = d8 * t[3] + d9 * t[7] + d10 * t[11] + d11 * t[15];
  out[12] = d12 * t[0] + d13 * t[4] + d14 * t[8] + d15 * t[12];
  out[13] = d12 * t[1] + d13 * t[5] + d14 * t[9] + d15 * t[13];
  out[14] = d12 * t[2] + d13 * t[6] + d14 * t[10] + d15 * t[14];
  out[15] = d12 * t[3] + d13 * t[7] + d14 * t[11] + d15 * t[15];
}

// ---------------------------------------------------------------------------------------------
// Complete per-item between factors: residual r = Log(Δ L⁻¹ R) and, when J is not null, the
// Jacobian [∂r/∂L | ∂r/∂R] (row-major), written to the caller's memory (registers, shared memory
// or global). L, R: the two states; D: the measurement Δ (layouts as above). For many items,
// write r and J through a shared-memory stage and store a warp's items coalesced (cuNLS's
// between kernels do; see cunlsdx/README.md, Efficiency).
// ---------------------------------------------------------------------------------------------

/**
 * SE(3) between Jacobian (6 x 12) from the residual r = [φ, ρ] and Δ (16 floats), one thread:
 * [-J_l⁻¹(r) Ad(Δ) | J_r⁻¹(r)]. Uses the block structure: J_l⁻¹(r) = [[A, 0], [-A Q A, A]] with A =
 * J_l⁻¹(φ) of SO(3) and Q = Q_left(r); J_r⁻¹(r) = J_l⁻¹(-r) = [[Aᵀ, 0], [-Aᵀ Q(-r) Aᵀ, Aᵀ]]; Ad(Δ)
 * =
 * [[R, 0], [[t]x R, R]]. So the left block is -[[A R, 0], [(-A Q A + A [t]x) R, A R]]: 3 x 3
 * products only.
 */
__device__ __forceinline__ void SE3BetweenJacobian(const float *r, const float *D, float *J) {
  float A[9], h, k;
  lie::SO3JacobianLeftInverseCoefficients(r, &h, &k);
#pragma unroll
  for (int row = 0; row < 3; ++row) lie::SO3JacobianLeftInverseRow(r, h, k, row, A + 3 * row);
  float Q[9], Qn[9];
  lie::QLeftSE3(r, 3, Q);
  const float nr[6] = {-r[0], -r[1], -r[2], -r[3], -r[4], -r[5]};
  lie::QLeftSE3(nr, 3, Qn);
  const float R[9] = {D[0], D[1], D[2], D[4], D[5], D[6], D[8], D[9], D[10]};
  const float t[3] = {D[3], D[7], D[11]};
  // AR = A R; M = (-A Q A + A [t]x) R = A (-Q A + [t]x) R.
  float AR[9], QA[9], M[9], tmp[9];
  lie::MatMul3x3(A, R, AR);
  lie::MatMul3x3(Q, A, QA);
  const float tx[9] = {0.f, -t[2], t[1], t[2], 0.f, -t[0], -t[1], t[0], 0.f};
#pragma unroll
  for (int i = 0; i < 9; ++i) tmp[i] = tx[i] - QA[i];
  float W[9];
  lie::MatMul3x3(tmp, R, W);
  lie::MatMul3x3(A, W, M);
  // Right block lower-left: -Aᵀ Q(-r) Aᵀ.
  float At[9] = {A[0], A[3], A[6], A[1], A[4], A[7], A[2], A[5], A[8]};
  float QnAt[9], B2[9];
  lie::MatMul3x3(Qn, At, QnAt);
  lie::MatMul3x3(At, QnAt, B2);
#pragma unroll
  for (int i = 0; i < 3; ++i) {
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      float *top = J + i * 12, *bottom = J + (i + 3) * 12;
      top[j] = -AR[i * 3 + j];
      top[3 + j] = 0.f;
      bottom[j] = -M[i * 3 + j];
      bottom[3 + j] = -AR[i * 3 + j];
      top[6 + j] = At[i * 3 + j];
      top[9 + j] = 0.f;
      bottom[6 + j] = -B2[i * 3 + j];
      bottom[9 + j] = At[i * 3 + j];
    }
  }
}

/**
 * Columns `col` and 15 + `col` of the SL(4) between Jacobian [-Ad(Δ) | I] (15 x 30, row-major
 * at J), for Δ and Δ⁻¹ (row-major 4x4; ok = Δ invertible, else Ad = I). One column per thread:
 * 15 threads (a half-warp) fill an item's Jacobian.
 */
__device__ __forceinline__ void SL4BetweenJacobianColumn(const float *D, const float *Dinv, bool ok,
                                                         int col, float *J) {
  float ad[15];
  if (ok) {
    lie::SL4AdjointColumn(D, Dinv, col, ad);
  } else {
#pragma unroll
    for (int i = 0; i < 15; ++i) ad[i] = i == col ? 1.f : 0.f;
  }
#pragma unroll
  for (int row = 0; row < 15; ++row) {
    J[row * 30 + col] = -ad[row];
    J[row * 30 + 15 + col] = row == col ? 1.f : 0.f;
  }
}

/**
 * SL(4) between Jacobian (15 x 30) from Δ (16 floats), one thread: [-Ad(Δ) | I]. Approximate:
 * exact at a zero residual (it omits the inverse right Jacobian of the residual, as the cuNLS
 * SL(4) between factor always has), so a large residual converges slower and a nonzero-residual
 * optimum is slightly biased.
 */
__device__ __forceinline__ void SL4BetweenJacobian(const float *D, float *J) {
  float T[16], Tinv[16];
#pragma unroll
  for (int k = 0; k < 16; ++k) T[k] = D[k];
  const bool ok = lie::Inv4(T, Tinv);
  for (int col = 0; col < 15; ++col) SL4BetweenJacobianColumn(T, Tinv, ok, col, J);
}

/** SO(2): r = Log(Lᵀ R Δ) (1 float), J = [-1 | 1]. */
__device__ __forceinline__ void SO2BetweenLinearize(const float *L, const float *R, const float *D,
                                                    float *r, float *J) {
  float E[4];
  SO2BetweenError(L, R, D, E);
  r[0] = atan2f(E[2], E[0]);
  if (J != nullptr) {
    J[0] = -1.f;
    J[1] = 1.f;
  }
}

/** SO(3): r = Log(Lᵀ R Δ) (3 floats), J 3 x 6. */
__device__ __forceinline__ void SO3BetweenLinearize(const float *L, const float *R, const float *D,
                                                    float *r, float *J) {
  float E[9];
  SO3BetweenError(L, R, D, E);
  lie::LogSO3(E, 3, r);
  if (J != nullptr) SO3BetweenJacobian(r, D, J);
}

/** SE(2): r = Log(Δ L⁻¹ R) (3 floats, [v, θ]), J 3 x 6. */
__device__ __forceinline__ void SE2BetweenLinearize(const float *L, const float *R, const float *D,
                                                    float *r, float *J) {
  float E[9];
  SE2BetweenError(L, R, D, E);
  lie::LogSE2(E, r);
  if (J != nullptr) SE2BetweenJacobian(r, D, J);
}

/** SE(3): r = Log(Δ L⁻¹ R) (6 floats, [φ, ρ]), J 6 x 12. */
__device__ __forceinline__ void SE3BetweenLinearize(const float *L, const float *R, const float *D,
                                                    float *r, float *J) {
  float E[16];
  SE3BetweenError(L, R, D, E);
  lie::LogSE3(E, 4, r);
  if (J != nullptr) SE3BetweenJacobian(r, D, J);
}

/** Sim(2): r = Log(Δ L⁻¹ R) (4 floats, [u, θ, λ]), J 4 x 8. */
__device__ __forceinline__ void Sim2BetweenLinearize(const float *L, const float *R, const float *D,
                                                     float *r, float *J) {
  float E[9];
  Sim2BetweenError(L, R, D, E);
  lie::LogSim2(E, r);
  if (J != nullptr) Sim2BetweenJacobian(r, D, J);
}

/** Sim(3): r = Log(Δ L⁻¹ R) (7 floats, [w, u, λ]), J 7 x 14. */
__device__ __forceinline__ void Sim3BetweenLinearize(const float *L, const float *R, const float *D,
                                                     float *r, float *J) {
  float E[16];
  Sim3BetweenError(L, R, D, E);
  lie::LogSim3(E, r);
  if (J != nullptr) Sim3BetweenJacobian(r, D, J);
}

/** SL(4): r = Log(Δ L⁻¹ R) (15 floats), J 15 x 30 (SL4BetweenJacobian: approximate). */
__device__ __forceinline__ void SL4BetweenLinearize(const float *L, const float *R, const float *D,
                                                    float *r, float *J) {
  float E[16];
  SL4BetweenError(L, R, D, E);
  lie::LogSL4(E, r);
  if (J != nullptr) SL4BetweenJacobian(D, J);
}

}  // namespace factor
}  // namespace cunlsdx
