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
 * @file sl4.cuh
 * @brief SL(4): inverse by adjugate and the adjoint entries in the sl(4) basis. *
 * Conventions: right perturbation X Exp(δ); matrices row-major; SE(2) tangent
 * [v_x, v_y, θ], SE(3) tangent [φ, ρ] with t = J_l(φ) ρ.
 * Device code only: compiles with NVRTC.
 */

#pragma once

#include "cunlsdx/core/memory.cuh"
#include "cunlsdx/lie/so3.cuh"

namespace cunlsdx {
namespace lie {

/**
 * M^{-1} via adjugate / determinant from the 12 2x2 sub-determinants of rows
 * {0,1} and {2,3}. Returns false (R untouched) if |det M| < 1e-7.
 */
__device__ __forceinline__ bool Inv4(const float *M, float *R) {
  const float s0 = M[0] * M[5] - M[1] * M[4];
  const float s1 = M[0] * M[6] - M[2] * M[4];
  const float s2 = M[0] * M[7] - M[3] * M[4];
  const float s3 = M[1] * M[6] - M[2] * M[5];
  const float s4 = M[1] * M[7] - M[3] * M[5];
  const float s5 = M[2] * M[7] - M[3] * M[6];

  const float c0 = M[8] * M[13] - M[9] * M[12];
  const float c1 = M[8] * M[14] - M[10] * M[12];
  const float c2 = M[8] * M[15] - M[11] * M[12];
  const float c3 = M[9] * M[14] - M[10] * M[13];
  const float c4 = M[9] * M[15] - M[11] * M[13];
  const float c5 = M[10] * M[15] - M[11] * M[14];

  const float det = s0 * c5 - s1 * c4 + s2 * c3 + s3 * c2 - s4 * c1 + s5 * c0;
  if (fabsf(det) < 1e-7f) {
    return false;
  }
  const float d = __frcp_rn(det);  // == 1.0f / det, bitwise

  R[0] = d * (M[5] * c5 - M[6] * c4 + M[7] * c3);
  R[1] = d * (-M[1] * c5 + M[2] * c4 - M[3] * c3);
  R[2] = d * (M[13] * s5 - M[14] * s4 + M[15] * s3);
  R[3] = d * (-M[9] * s5 + M[10] * s4 - M[11] * s3);

  R[4] = d * (-M[4] * c5 + M[6] * c2 - M[7] * c1);
  R[5] = d * (M[0] * c5 - M[2] * c2 + M[3] * c1);
  R[6] = d * (-M[12] * s5 + M[14] * s2 - M[15] * s1);
  R[7] = d * (M[8] * s5 - M[10] * s2 + M[11] * s1);

  R[8] = d * (M[4] * c4 - M[5] * c2 + M[7] * c0);
  R[9] = d * (-M[0] * c4 + M[1] * c2 - M[3] * c0);
  R[10] = d * (M[12] * s4 - M[13] * s2 + M[15] * s0);
  R[11] = d * (-M[8] * s4 + M[9] * s2 - M[11] * s0);

  R[12] = d * (-M[4] * c3 + M[5] * c1 - M[6] * c0);
  R[13] = d * (M[0] * c3 - M[1] * c1 + M[2] * c0);
  R[14] = d * (-M[12] * s3 + M[13] * s1 - M[14] * s0);
  R[15] = d * (M[8] * s3 - M[9] * s1 + M[10] * s0);
  return true;
}

/**
 * Nonzero entries of column `col` of the 16x15 orthonormal VEC_TO_ALG matrix
 * (the sl(4) basis): up to four (row, value) pairs; returns the count (2-4).
 * cols 0-5: (E_ij - E_ji)/sqrt2, 6-11: (E_ij + E_ji)/sqrt2, 12-14: diagonal.
 */
__device__ __forceinline__ int SL4BasisColumnSupport(int col, int *rows, float *vals) {
  constexpr float kInvSqrt2 = 0.7071067811865475244f;
  constexpr float kInvSqrt6 = 0.4082482904638630164f;
  constexpr float kInvSqrt12 = 0.2886751345948128823f;
  constexpr int kPairs[6][2] = {{0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}};
  if (col < 6) {
    const int p = col;
    rows[0] = kPairs[p][0] * 4 + kPairs[p][1];
    vals[0] = kInvSqrt2;
    rows[1] = kPairs[p][1] * 4 + kPairs[p][0];
    vals[1] = -kInvSqrt2;
    return 2;
  }
  if (col < 12) {
    const int p = col - 6;
    rows[0] = kPairs[p][0] * 4 + kPairs[p][1];
    vals[0] = kInvSqrt2;
    rows[1] = kPairs[p][1] * 4 + kPairs[p][0];
    vals[1] = kInvSqrt2;
    return 2;
  }
  if (col == 12) {
    rows[0] = 0;
    vals[0] = kInvSqrt2;
    rows[1] = 5;
    vals[1] = -kInvSqrt2;
    return 2;
  }
  if (col == 13) {
    rows[0] = 0;
    vals[0] = kInvSqrt6;
    rows[1] = 5;
    vals[1] = kInvSqrt6;
    rows[2] = 10;
    vals[2] = -2.f * kInvSqrt6;
    return 3;
  }
  rows[0] = 0;
  vals[0] = kInvSqrt12;
  rows[1] = 5;
  vals[1] = kInvSqrt12;
  rows[2] = 10;
  vals[2] = kInvSqrt12;
  rows[3] = 15;
  vals[3] = -3.f * kInvSqrt12;
  return 4;
}

// ---- SL(4) maps: hat / vee between R^15 and sl(4), matrix exp / log, projection to SL(4).

// Orthonormal basis scaling constants: 1/√2, 1/√6, 1/√12.
constexpr float kInvSqrt2 = 0.7071067811865475244f;
constexpr float kInvSqrt6 = 0.4082482904638630164f;
constexpr float kInvSqrt12 = 0.2886751345948128823f;

// ============================================================================
// 4×4 Matrix Utilities
// ============================================================================

// C = A * B  (row-major 4×4).
__device__ inline void Mat4Mul(const float *__restrict__ A, const float *__restrict__ B,
                               float *__restrict__ C) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float s = 0.f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        s += A[i * 4 + k] * B[k * 4 + j];
      }
      C[i * 4 + j] = s;
    }
  }
}

// B = A  (16 floats).
__device__ inline void Mat4Copy(const float *A, float *B) {
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    B[i] = A[i];
  }
}

// Mean absolute value of all 16 entries.  A cheap proxy for the spectral
// radius, used to decide how many times to halve A in scaling-and-squaring.
__device__ inline float Mat4MeanAbs(const float *A) {
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    s += fabsf(A[i]);
  }
  return s * 0.0625f;  // 1/16
}

// Whether flat index i is on the 4×4 diagonal (row == col).
__device__ __forceinline__ bool IsDiag4(int i) { return (i & 3) == (i >> 2); }

// Frobenius norm of A − I, computed without materializing I in registers.
__device__ inline float Mat4FrobeniusDiffFromIdentity(const float *A) {
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    float d = A[i] - (IsDiag4(i) ? 1.f : 0.f);
    s += d * d;
  }
  return sqrtf(s);
}

// ============================================================================
// 4×4 Determinant and Inverse
//
// Both use the Laplace expansion by 2×2 sub-determinants ("minors") formed
// from the top two rows {0,1} and the bottom two rows {2,3}.
//
// For each pair of column indices (a,b) with a < b in {0,1,2,3}:
//   s_k = M[0,a]*M[1,b] − M[0,b]*M[1,a]   (top rows, 6 values)
//   c_k = M[2,a]*M[3,b] − M[2,b]*M[3,a]   (bottom rows, 6 values)
//
// where k enumerates the 6 column pairs: (0,1),(0,2),(0,3),(1,2),(1,3),(2,3).
//
// The determinant is then:
//   det(M) = s0*c5 − s1*c4 + s2*c3 + s3*c2 − s4*c1 + s5*c0
//
// The inverse uses M^{-1} = adj(M)/det(M), where every adjugate entry can
// be expressed purely in terms of the 12 sub-determinants {s_k, c_k} and
// individual matrix elements.  This avoids redundant products: the original
// cofactor expansion recomputes the same 2×2 minors across multiple entries.
// ============================================================================

// det(M) for a row-major 4×4 matrix.  Uses 6 sub-determinants from rows {2,3}
// (c-minors) combined with a cofactor expansion along row 0.
__device__ inline float Det4(const float *M) {
  // 2×2 sub-determinants from rows 2 and 3.
  float c0 = M[8] * M[13] - M[9] * M[12];    // cols (0,1)
  float c1 = M[8] * M[14] - M[10] * M[12];   // cols (0,2)
  float c2 = M[8] * M[15] - M[11] * M[12];   // cols (0,3)
  float c3 = M[9] * M[14] - M[10] * M[13];   // cols (1,2)
  float c4 = M[9] * M[15] - M[11] * M[13];   // cols (1,3)
  float c5 = M[10] * M[15] - M[11] * M[14];  // cols (2,3)

  // Cofactor expansion along row 0.  Each 3×3 cofactor factors into
  // a dot product of one row-1 element with the c-minors.
  return M[0] * (M[5] * c5 - M[6] * c4 + M[7] * c3) - M[1] * (M[4] * c5 - M[6] * c2 + M[7] * c1) +
         M[2] * (M[4] * c4 - M[5] * c2 + M[7] * c0) - M[3] * (M[4] * c3 - M[5] * c1 + M[6] * c0);
}

// ============================================================================
// SL(4) Lie Algebra: Hat and Vee Maps
//
// Hat:  R^15 → sl(4)  (tangent vector → traceless 4×4 matrix)
// Vee:  sl(4) → R^15  (inverse of Hat)
//
// For each off-diagonal pair (i,j) with i < j (6 pairs), indexed by k:
//   A[i,j] = (1/√2)(xi[k] + xi[k+6])     rotation + shear
//   A[j,i] = (1/√2)(xi[k+6] − xi[k])     shear − rotation
//
// The diagonal is spanned by 3 traceless orthonormal vectors:
//   H₁ = (1/√2) diag(1,−1, 0, 0)
//   H₂ = (1/√6) diag(1, 1,−2, 0)
//   H₃ = (1/√12)diag(1, 1, 1,−3)
// ============================================================================

// Hat map: xi ∈ R^15 → A ∈ sl(4) ⊂ R^{4×4}.
__device__ inline void SL4Hat(const float *xi, float *A) {
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    A[i] = 0.f;
  }

  // Off-diagonal entries.  Pair ordering: (0,1),(0,2),(0,3),(1,2),(1,3),(2,3).
  // Upper-triangle flat index:  1,  2,  3,  6,  7, 11
  // Lower-triangle flat index:  4,  8, 12,  9, 13, 14
  constexpr int kUpper[] = {1, 2, 3, 6, 7, 11};
  constexpr int kLower[] = {4, 8, 12, 9, 13, 14};
#pragma unroll
  for (int k = 0; k < 6; ++k) {
    float r = kInvSqrt2 * xi[k];
    float s = kInvSqrt2 * xi[k + 6];
    A[kUpper[k]] = r + s;
    A[kLower[k]] = s - r;
  }

  // Traceless diagonal: sum of h_i * H_i basis matrices.
  float h1 = kInvSqrt2 * xi[12];
  float h2 = kInvSqrt6 * xi[13];
  float h3 = kInvSqrt12 * xi[14];
  A[0] = h1 + h2 + h3;
  A[5] = -h1 + h2 + h3;
  A[10] = -2.f * h2 + h3;
  A[15] = -3.f * h3;
}

// Vee map: A ∈ sl(4) → xi ∈ R^15  (inverse of Hat).
//
// From Hat we have:
//   A[i,j] + A[j,i] = (2/√2) xi[k+6]  →  xi[k+6] = (1/√2)(A[i,j] + A[j,i])
//   A[i,j] − A[j,i] = (2/√2) xi[k]    →  xi[k]   = (1/√2)(A[i,j] − A[j,i])
//
// The diagonal components are recovered by inverting the H-basis expansion.
__device__ inline void SL4Vee(const float *M, float *xi) {
  constexpr int kUpper[] = {1, 2, 3, 6, 7, 11};
  constexpr int kLower[] = {4, 8, 12, 9, 13, 14};
#pragma unroll
  for (int k = 0; k < 6; ++k) {
    float u = M[kUpper[k]];
    float l = M[kLower[k]];
    xi[k] = kInvSqrt2 * (u - l);
    xi[k + 6] = kInvSqrt2 * (u + l);
  }
  // Invert the diagonal basis: H = [h1 h2 h3] * [H₁; H₂; H₃].
  // xi[12] = ⟨H, H₁⟩ = (1/√2)(A[0,0] − A[1,1])
  // xi[13] = ⟨H, H₂⟩ = (1/√6)(A[0,0] + A[1,1] − 2 A[2,2])
  // xi[14] = ⟨H, H₃⟩ = (1/√12)(A[0,0] + A[1,1] + A[2,2] − 3 A[3,3])
  xi[12] = kInvSqrt2 * (M[0] - M[5]);
  xi[13] = kInvSqrt6 * (M[0] + M[5] - 2.f * M[10]);
  xi[14] = kInvSqrt12 * (M[0] + M[5] + M[10] - 3.f * M[15]);
}

// ============================================================================
// Matrix Exponential and Logarithm
//
// exp(A):
//   Scaling: halve A until ‖A‖ < 0.5, counting s halvings.
//   Taylor via Horner:  exp(B) = I + B(I + B/2(I + B/3(… + B/N)))
//   Squaring: square the result s times to recover exp(A) = exp(B)^{2^s}.
//
// log(T):
//   Inverse scaling: repeatedly take matrix square root of T until T ≈ I.
//   Series via Horner:  log(I+X) = X · P(X) where
//     P(X) = 1 − X/2 + X²/3 − …  evaluated in Horner form.
//   Scale: multiply by 2^s to compensate the s square-roots.
//
// The Horner form reduces register pressure compared to maintaining separate
// accumulator and power arrays (48 vs 64 floats of live state).
// ============================================================================

// exp(A) via Taylor with scaling-and-squaring.  Order 20 gives ~7 digits of
// accuracy for ‖A‖ ≤ 0.5, sufficient for float32 work.
__device__ inline void Mat4Exp(const float *A, float *E) {
  float B[16];
  Mat4Copy(A, B);
  int s = 0;
  float norm = Mat4MeanAbs(B);
  while (norm > 0.5f && s < 32) {
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      B[i] *= 0.5f;
    }
    norm *= 0.5f;
    ++s;
  }

  // Horner evaluation of I + B + B²/2! + … + B^N/N!
  //   Q = I + B/N   (innermost term)
  //   for k = N−1 down to 1:  Q ← I + (B*Q)/k
  constexpr int kOrder = 20;
  float Q[16];
  float inv_n = 1.f / static_cast<float>(kOrder);
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    Q[i] = inv_n * B[i];
  }
  Q[0] += 1.f;
  Q[5] += 1.f;
  Q[10] += 1.f;
  Q[15] += 1.f;

  for (int k = kOrder - 1; k >= 1; --k) {
    float T[16];
    Mat4Mul(B, Q, T);
    float inv_k = 1.f / static_cast<float>(k);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      Q[i] = inv_k * T[i];
    }
    Q[0] += 1.f;
    Q[5] += 1.f;
    Q[10] += 1.f;
    Q[15] += 1.f;
  }

  // Repeated squaring: exp(A) = exp(B)^{2^s}.
  Mat4Copy(Q, E);
  for (int i = 0; i < s; ++i) {
    float T[16];
    Mat4Mul(E, E, T);
    Mat4Copy(T, E);
  }
}

// Matrix square root via the Denman–Beavers iteration:
//   Y_0 = A, Z_0 = I;  Y_{k+1} = (Y_k + Z_k^{-1}) / 2,  Z_{k+1} = (Z_k + Y_k^{-1}) / 2,
// with Y_k → √A and Z_k → √A^{-1}. Converges quadratically when A has no
// eigenvalues on R⁻ and, unlike the plain Newton iteration X ← (X + A X^{-1}) / 2,
// is numerically stable for non-normal A. Terminates when ‖Y_{k+1} − Y_k‖_F < ε.
__device__ inline void Mat4SqrtNewton(const float *A, float *S) {
  float Y[16], Z[16], Yi[16], Zi[16];
  Mat4Copy(A, Y);
#pragma unroll
  for (int i = 0; i < 16; ++i) Z[i] = IsDiag4(i) ? 1.f : 0.f;
  for (int it = 0; it < 32; ++it) {
    if (!Inv4(Y, Yi) || !Inv4(Z, Zi)) {
#pragma unroll
      for (int i = 0; i < 16; ++i) S[i] = IsDiag4(i) ? 1.f : 0.f;
      return;
    }
    float diff_sq = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      float yn = 0.5f * (Y[i] + Zi[i]);
      float d = Y[i] - yn;
      diff_sq += d * d;
      Y[i] = yn;
      Z[i] = 0.5f * (Z[i] + Yi[i]);
    }
    if (sqrtf(diff_sq) < 1e-6f) {
      break;
    }
  }
  Mat4Copy(Y, S);
}

// log(T) via inverse scaling-and-squaring.
//
//   1. Repeatedly take √T until T ≈ I (‖T − I‖_F < 0.45), count s roots.
//   2. Let X = T − I.  Evaluate log(I+X) = X · P(X) via Horner where
//        P(X) = 1 − X/2 + X²/3 − … + (−1)^{N−1} X^{N−1}/N
//   3. Multiply by 2^s.
__device__ inline void Mat4Log(const float *T, float *L) {
  float B[16], P[16];
  Mat4Copy(T, B);
  int s = 0;
  while (Mat4FrobeniusDiffFromIdentity(B) > 0.45f && s < 32) {
    Mat4SqrtNewton(B, P);
    Mat4Copy(P, B);
    ++s;
  }

  // B ← B − I  (reuse B as the deviation from identity)
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    if (IsDiag4(i)) B[i] -= 1.f;
  }

  // Horner evaluation of P(B) = sum_{k=0}^{N-1} c_k B^k
  //   where c_k = (−1)^k / (k+1).
  //
  // Start with the innermost coefficient:  P = c_{N-1} I
  // Then for k = N−2 down to 0:  P ← c_k I + B * P
  constexpr int kLogOrder = 24;
  float c = ((kLogOrder - 1) % 2 == 0) ? 1.f / static_cast<float>(kLogOrder)
                                       : -1.f / static_cast<float>(kLogOrder);
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    P[i] = IsDiag4(i) ? c : 0.f;
  }

  float W[16];
  for (int k = kLogOrder - 2; k >= 0; --k) {
    Mat4Mul(B, P, W);
    c = (k % 2 == 0) ? 1.f / static_cast<float>(k + 1) : -1.f / static_cast<float>(k + 1);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      P[i] = W[i] + (IsDiag4(i) ? c : 0.f);
    }
  }

  // L = B * P(B), then scale by 2^s.
  Mat4Mul(B, P, L);
  float scale = ldexpf(1.0f, s);
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    L[i] *= scale;
  }
}

// ============================================================================
// SL(4) Group Operations
// ============================================================================

// Project a 4×4 matrix to SL(4) by normalizing: T ← T / det(T)^{1/4}.
__device__ inline void ProjectToSL4(float *M) {
  float d = Det4(M);
  if (!(d > 0.f) || !isfinite(d)) {
    return;
  }
  float sc = powf(d, -0.25f);
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    M[i] *= sc;
  }
}

/** Exp of SL(4): ξ ∈ R^15 -> T = ProjectToSL4(exp(Hat(ξ))) (contiguous 4x4). */
__device__ inline void ExpSL4(const float *xi, float *T) {
  float H[16];
  SL4Hat(xi, H);
  Mat4Exp(H, T);
  ProjectToSL4(T);
}

/** Log of SL(4): T (contiguous 4x4) -> ξ = Vee(log(T)) ∈ R^15. */
__device__ inline void LogSL4(const float *T, float *xi) {
  float L[16];
  Mat4Log(T, L);
  SL4Vee(L, xi);
}

/**
 * Column j of Ad(T) for SL(4) (15 floats): Vee(T E_j T⁻¹), with E_j the j-th orthonormal sl(4)
 * basis matrix (SL4BasisColumnSupport: 2 to 4 nonzeros, so at most four 4 x 4 outer products).
 * T and T⁻¹ row-major 4x4 (keep them in shared or global memory when j varies at run time:
 * indexing registers with the basis indices would put them in local memory).
 */
__device__ inline void SL4AdjointColumn(const float *T, const float *Tinv, int j, float *column) {
  int rows[4];
  float vals[4];
  const int nnz = SL4BasisColumnSupport(j, rows, vals);
  float X[16];
#pragma unroll
  for (int k = 0; k < 16; ++k) X[k] = 0.f;
  for (int e = 0; e < nnz; ++e) {
    const int p = rows[e] >> 2, q = rows[e] & 3;
    const float v = vals[e];
    // X += v T[:, p] Tinv[q, :]
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float a = v * T[i * 4 + p];
#pragma unroll
      for (int l = 0; l < 4; ++l) X[i * 4 + l] += a * Tinv[q * 4 + l];
    }
  }
  SL4Vee(X, column);
}

}  // namespace lie
}  // namespace cunlsdx
