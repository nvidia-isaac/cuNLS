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
 * @file information.cuh
 * @brief Weighting by square-root information matrices. Per vector: y = S x in
 * place, S the row-major m x m sqrt-information matrix of the item's factor (the residual of an
 * item, or one column of its Jacobian), with a fixed summation order, so an item gives bitwise
 * the same result however many items are evaluated together. Per factor: the closed-form sqrt
 * information of the constant-velocity and constant-acceleration motion priors. Device code
 * only: compiles with NVRTC.
 *
 * Vector layout: vector v belongs to item v / vectors_per_item and starts at
 * data[(v / vectors_per_item) * item_stride + (v % vectors_per_item)], element stride
 * element_stride. Residuals: one vector per item, element stride 1. Jacobians (m x J row-major
 * per item): one vector per column, element stride J.
 */

#pragma once

#include "cunlsdx/core/items.h"

namespace cunlsdx {
namespace factor {

/** Start of vector v (see the file comment). */
__device__ __forceinline__ float *SqrtInformationVector(float *data, int v, int vectors_per_item,
                                                        int item_stride) {
  return data + static_cast<size_t>(v / vectors_per_item) * item_stride + (v % vectors_per_item);
}

/**
 * y = S x in place for vector v, x staged in `buf` (residual_size floats, buf_stride apart:
 * typically shared memory, buf = staging + threadIdx.x, buf_stride = blockDim.x). S is
 * sqrt_information[items.Factor(v / vectors_per_item)] (residual_size² floats each).
 */
__device__ __forceinline__ void SqrtInformationStagedVector(
    const FactorItems &items, const float *sqrt_information, float *data, int residual_size,
    int vectors_per_item, int item_stride, int element_stride, int v, float *buf, int buf_stride) {
  const int m = items.Factor(v / vectors_per_item);
  const float *S = sqrt_information + static_cast<size_t>(m) * residual_size * residual_size;
  float *x = SqrtInformationVector(data, v, vectors_per_item, item_stride);

  for (int k = 0; k < residual_size; ++k) {
    buf[k * buf_stride] = x[k * element_stride];
  }
  for (int i = 0; i < residual_size; ++i) {
    float acc = 0.0f;
    for (int k = 0; k < residual_size; ++k) {
      acc += S[i * residual_size + k] * buf[k * buf_stride];
    }
    x[i * element_stride] = acc;
  }
}

/**
 * Same as SqrtInformationStagedVector without staging, for residual sizes too large to stage:
 * reads x and S from global memory, writes y = S x to `y` (residual_size floats owned by this
 * vector), then copies it back over x. Same summation order as the staged version.
 */
__device__ __forceinline__ void SqrtInformationDirectVector(const FactorItems &items,
                                                            const float *sqrt_information,
                                                            float *data, int residual_size,
                                                            int vectors_per_item, int item_stride,
                                                            int element_stride, int v, float *y) {
  const int m = items.Factor(v / vectors_per_item);
  const float *S = sqrt_information + static_cast<size_t>(m) * residual_size * residual_size;
  float *x = SqrtInformationVector(data, v, vectors_per_item, item_stride);
  for (int i = 0; i < residual_size; ++i) {
    float acc = 0.0f;
    for (int k = 0; k < residual_size; ++k) {
      acc += S[i * residual_size + k] * x[k * element_stride];
    }
    y[i] = acc;
  }
  for (int i = 0; i < residual_size; ++i) {
    x[i * element_stride] = y[i];
  }
}

/**
 * Constant-velocity sqrt information of factor f: S = L_M(dt)ᵀ ⊗ diag(1/sqrt(qc)), row-major
 * (2 Dim) x (2 Dim) at out[f (2 Dim)²..], with L_M(dt) = [[2 sqrt(3)/dt^1.5, 0],
 * [-sqrt(3)/dt^0.5, 1/dt^0.5]] the Cholesky factor of M(dt) = [[12/dt³, -6/dt²], [-6/dt², 4/dt]]
 * (Sᵀ S = M(dt) ⊗ Qc⁻¹). dt[f] the time step, qc_diag the Dim process-noise PSD entries.
 */
template <int Dim>
__device__ __forceinline__ void ConstantVelocitySqrtInformationItem(const float *dt,
                                                                    const float *qc_diag, int f,
                                                                    float *sqrt_information_out) {
  constexpr int N = 2 * Dim;
  const float t = dt[f];
  const float inv_sqrt_t = rsqrtf(t);
  const float l11 = 2.0f * 1.7320508f * inv_sqrt_t * inv_sqrt_t * inv_sqrt_t;  // 2*sqrt(3)/t^1.5
  const float l21 = -1.7320508f * inv_sqrt_t;                                  // -sqrt(3)/sqrt(t)
  const float l22 = inv_sqrt_t;                                                // 1/sqrt(t)
  const float lm[2][2] = {{l11, 0.0f}, {l21, l22}};

  float *out = sqrt_information_out + (size_t)f * N * N;
#pragma unroll
  for (int r = 0; r < N * N; r++) out[r] = 0.0f;

    // M(dt) = lm * lm^T (lm lower-triangular). The weighting needs S with
    // S^T S == M, i.e. S = lm^T (upper-triangular): write lm[p][q] to block
    // position (q, p), not (p, q).
#pragma unroll
  for (int p = 0; p < 2; p++)
#pragma unroll
    for (int q = 0; q < 2; q++) {
      if (lm[p][q] == 0.0f) continue;
      for (int i = 0; i < Dim; i++) {
        const float inv_sqrt_qc = rsqrtf(qc_diag[i]);
        out[(q * Dim + i) * N + (p * Dim + i)] = lm[p][q] * inv_sqrt_qc;
      }
    }
}

/**
 * Constant-acceleration sqrt information of factor f: as ConstantVelocitySqrtInformationItem
 * with the 3 x 3 Cholesky factor of M(dt) = [[720/dt⁵, -360/dt⁴, 60/dt³], [-360/dt⁴, 192/dt³,
 * -36/dt²], [60/dt³, -36/dt², 9/dt]]; (3 Dim) x (3 Dim) at out[f (3 Dim)²..].
 */
template <int Dim>
__device__ __forceinline__ void ConstantAccelerationSqrtInformationItem(
    const float *dt, const float *qc_diag, int f, float *sqrt_information_out) {
  constexpr int N = 3 * Dim;
  const float t = dt[f];
  const float inv_sqrt_t = rsqrtf(t);
  const float t_m1 = inv_sqrt_t * inv_sqrt_t;  // 1/t
  const float t_m1_5 = t_m1 * inv_sqrt_t;      // 1/t^1.5
  const float t_m2_5 = t_m1 * t_m1_5;          // 1/t^2.5
  const float sqrt5 = 2.2360680f;
  const float sqrt3 = 1.7320508f;

  const float l11 = 12.0f * sqrt5 * t_m2_5;
  const float l21 = -6.0f * sqrt5 * t_m1_5;
  const float l22 = 2.0f * sqrt3 * t_m1_5;
  const float l31 = sqrt5 * inv_sqrt_t;
  const float l32 = -sqrt3 * inv_sqrt_t;
  const float l33 = inv_sqrt_t;
  const float lm[3][3] = {{l11, 0.0f, 0.0f}, {l21, l22, 0.0f}, {l31, l32, l33}};

  float *out = sqrt_information_out + (size_t)f * N * N;
#pragma unroll
  for (int r = 0; r < N * N; r++) out[r] = 0.0f;

    // Same transpose reasoning as the constant-velocity case: write lm[p][q]
    // to block position (q, p).
#pragma unroll
  for (int p = 0; p < 3; p++)
#pragma unroll
    for (int q = 0; q < 3; q++) {
      if (lm[p][q] == 0.0f) continue;
      for (int i = 0; i < Dim; i++) {
        const float inv_sqrt_qc = rsqrtf(qc_diag[i]);
        out[(q * Dim + i) * N + (p * Dim + i)] = lm[p][q] * inv_sqrt_qc;
      }
    }
}

}  // namespace factor
}  // namespace cunlsdx
