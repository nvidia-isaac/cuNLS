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
 * @file prior.cuh
 * @brief Prior factors, r = Log(Z⁻¹ X) for a state X and a measured element Z
 * (r = x - z for vectors). Per item: the error E = Z⁻¹ X of each Lie group (the caller
 * then takes r = Log(E) and J = J_r⁻¹(r) with cunlsdx/lie/), and the whole residual and
 * Jacobian of vector and SO(2) priors. Device code only: compiles with NVRTC.
 */

#pragma once

#include "cunlsdx/core/items.h"
#include "cunlsdx/lie/lie.cuh"

namespace cunlsdx {
namespace factor {

/**
 * Vector prior, one item: r = x - z (dim floats), J = I (dim x dim). Either output may be null.
 */
__device__ __forceinline__ void VectorPriorLinearize(const float *x, const float *z, int dim,
                                                     float *r, float *J) {
  if (r != nullptr) {
    for (int i = 0; i < dim; i++) r[i] = x[i] - z[i];
  }
  if (J != nullptr) {
    for (int i = 0; i < dim; i++) {
      for (int j = 0; j < dim; j++) J[i * dim + j] = i == j ? 1.f : 0.f;
    }
  }
}

/** VectorPriorLinearize of item t of `items` (FactorItems layout; either output may be null). */
__device__ __forceinline__ void VectorPriorItem(const FactorItems &items, int t,
                                                const float *observations, int dim) {
  VectorPriorLinearize(items.state_pointers[t], observations + items.Factor(t) * dim, dim,
                       items.residuals != nullptr ? items.residuals + dim * t : nullptr,
                       items.jacobians != nullptr
                           ? items.jacobians + static_cast<long long>(dim) * dim * t
                           : nullptr);
}

/**
 * SO(2) prior, one item: r = Log(Zᵀ X) = atan2(sin, cos) (1 float), J = 1 (states and
 * measurements are row-major 2 x 2 rotations). Either output may be null.
 */
__device__ __forceinline__ void SO2PriorLinearize(const float *X, const float *Z, float *r,
                                                  float *J) {
  const float c_curr = X[0], s_curr = X[2];
  const float c_tgt = Z[0], s_tgt = Z[2];
  const float c_err = c_tgt * c_curr + s_tgt * s_curr;
  const float s_err = c_tgt * s_curr - s_tgt * c_curr;
  if (r != nullptr) r[0] = atan2f(s_err, c_err);
  if (J != nullptr) J[0] = 1.0f;
}

/** SO2PriorLinearize of item t of `items` (FactorItems layout; either output may be null). */
__device__ __forceinline__ void SO2PriorItem(const FactorItems &items, int t,
                                             const float *observations) {
  SO2PriorLinearize(items.state_pointers[t], observations + items.Factor(t) * 4,
                    items.residuals != nullptr ? items.residuals + t : nullptr,
                    items.jacobians != nullptr ? items.jacobians + t : nullptr);
}

/** E = Zᵀ X for SO(3) (row-major 3 x 3): X the state, Z the measured rotation. */
__device__ __forceinline__ void SO3PriorError(const float *C, const float *T, float *error) {
  float *__restrict__ out = error;

  // Load both 3x3 matrices into registers
  const float c0 = C[0], c1 = C[1], c2 = C[2];
  const float c3 = C[3], c4 = C[4], c5 = C[5];
  const float c6 = C[6], c7 = C[7], c8 = C[8];

  const float t0 = T[0], t1 = T[1], t2 = T[2];
  const float t3 = T[3], t4 = T[4], t5 = T[5];
  const float t6 = T[6], t7 = T[7], t8 = T[8];

  // R_error = T^T * C  (fully unrolled, 27 FMAs)
  out[0] = t0 * c0 + t3 * c3 + t6 * c6;
  out[1] = t0 * c1 + t3 * c4 + t6 * c7;
  out[2] = t0 * c2 + t3 * c5 + t6 * c8;
  out[3] = t1 * c0 + t4 * c3 + t7 * c6;
  out[4] = t1 * c1 + t4 * c4 + t7 * c7;
  out[5] = t1 * c2 + t4 * c5 + t7 * c8;
  out[6] = t2 * c0 + t5 * c3 + t8 * c6;
  out[7] = t2 * c1 + t5 * c4 + t8 * c7;
  out[8] = t2 * c2 + t5 * c5 + t8 * c8;
}

/** E = Z⁻¹ X for SE(2) (row-major 3 x 3). */
__device__ __forceinline__ void SE2PriorError(const float *C, const float *T, float *error) {
  // Issue the state loads before deriving T^{-1}, so both global reads are in flight.
  const float c00 = C[0], c01 = C[1], c02 = C[2];
  const float c10 = C[3], c11 = C[4], c12 = C[5];
  float I[9];  // T_target^{-1}, derived from the measurement in place
  lie::InverseSE2(T, I);
  float *__restrict__ out = error;

  const float i00 = I[0], i01 = I[1], i02 = I[2];
  const float i10 = I[3], i11 = I[4], i12 = I[5];

  out[0] = i00 * c00 + i01 * c10;
  out[1] = i00 * c01 + i01 * c11;
  out[2] = i00 * c02 + i01 * c12 + i02;
  out[3] = i10 * c00 + i11 * c10;
  out[4] = i10 * c01 + i11 * c11;
  out[5] = i10 * c02 + i11 * c12 + i12;
  out[6] = 0.0f;
  out[7] = 0.0f;
  out[8] = 1.0f;
}

/** E = Z⁻¹ X for SE(3) (row-major 4 x 4; X and Z 16-byte aligned). */
__device__ __forceinline__ void SE3PriorError(const float *C, const float *T, float *error) {
  // Load the measurement and the state with vector loads, then derive T^{-1}
  // from registers.
  float tv[16], cv[16];
  Load16(T, tv);
  Load16(C, cv);
  const float c00 = cv[0], c01 = cv[1], c02 = cv[2], c03 = cv[3];
  const float c10 = cv[4], c11 = cv[5], c12 = cv[6], c13 = cv[7];
  const float c20 = cv[8], c21 = cv[9], c22 = cv[10], c23 = cv[11];
  float I[16];  // T_target^{-1}, derived from the measurement in place
  lie::InverseSE3(tv, 4, I);
  float out[16];

  const float i00 = I[0], i01 = I[1], i02 = I[2], i03 = I[3];
  const float i10 = I[4], i11 = I[5], i12 = I[6], i13 = I[7];
  const float i20 = I[8], i21 = I[9], i22 = I[10], i23 = I[11];

  // out = I * C (row-major 3x4 active part; row 3 is [0 0 0 1]).
  out[0] = i00 * c00 + i01 * c10 + i02 * c20;
  out[1] = i00 * c01 + i01 * c11 + i02 * c21;
  out[2] = i00 * c02 + i01 * c12 + i02 * c22;
  out[3] = i00 * c03 + i01 * c13 + i02 * c23 + i03;

  out[4] = i10 * c00 + i11 * c10 + i12 * c20;
  out[5] = i10 * c01 + i11 * c11 + i12 * c21;
  out[6] = i10 * c02 + i11 * c12 + i12 * c22;
  out[7] = i10 * c03 + i11 * c13 + i12 * c23 + i13;

  out[8] = i20 * c00 + i21 * c10 + i22 * c20;
  out[9] = i20 * c01 + i21 * c11 + i22 * c21;
  out[10] = i20 * c02 + i21 * c12 + i22 * c22;
  out[11] = i20 * c03 + i21 * c13 + i22 * c23 + i23;

  out[12] = 0.0f;
  out[13] = 0.0f;
  out[14] = 0.0f;
  out[15] = 1.0f;
  Store16(error, out);
}

/** E = Z⁻¹ X for Sim(2) (row-major 3 x 3), into registers. */
__device__ __forceinline__ void Sim2PriorError(const float *C, const float *T, float (&out)[9]) {
  // Load the measurement and the state together, then derive T^{-1} from
  // registers (LoadsBarrier keeps the compiler from splitting the loads).
  float tv[9];
#pragma unroll
  for (int k = 0; k < 9; ++k) tv[k] = T[k];
  const float c0 = C[0], c1 = C[1], c2 = C[2];
  const float c3 = C[3], c4 = C[4], c5 = C[5];
  const float c6 = C[6], c7 = C[7], c8 = C[8];
  LoadsBarrier(tv);
  LoadsBarrier<9>({c0, c1, c2, c3, c4, c5, c6, c7, c8});
  float I[9];  // T_target^{-1}, derived from the measurement in place
  lie::InverseSim2(tv, I);

  const float i0 = I[0], i1 = I[1], i2 = I[2];
  const float i3 = I[3], i4 = I[4], i5 = I[5];
  const float i6 = I[6], i7 = I[7], i8 = I[8];

  out[0] = i0 * c0 + i1 * c3 + i2 * c6;
  out[1] = i0 * c1 + i1 * c4 + i2 * c7;
  out[2] = i0 * c2 + i1 * c5 + i2 * c8;
  out[3] = i3 * c0 + i4 * c3 + i5 * c6;
  out[4] = i3 * c1 + i4 * c4 + i5 * c7;
  out[5] = i3 * c2 + i4 * c5 + i5 * c8;
  out[6] = i6 * c0 + i7 * c3 + i8 * c6;
  out[7] = i6 * c1 + i7 * c4 + i8 * c7;
  out[8] = i6 * c2 + i7 * c5 + i8 * c8;
}

/** E = Z⁻¹ X for Sim(3) (row-major 4 x 4; X and Z 16-byte aligned). */
__device__ __forceinline__ void Sim3PriorError(const float *C, const float *T, float *error) {
  // Load the measurement and the state together, then derive T^{-1} from
  // registers (LoadsBarrier keeps the compiler from splitting the loads).
  float tv[16], cv[16];
  Load16(T, tv);
  Load16(C, cv);
  LoadsBarrier(tv);
  LoadsBarrier(cv);
  const float c0 = cv[0], c1 = cv[1], c2 = cv[2], c3 = cv[3];
  const float c4 = cv[4], c5 = cv[5], c6 = cv[6], c7 = cv[7];
  const float c8 = cv[8], c9 = cv[9], c10 = cv[10], c11 = cv[11];
  const float c12 = cv[12], c13 = cv[13], c14 = cv[14], c15 = cv[15];
  float I[16];  // T_target^{-1}, derived from the measurement in place
  lie::InverseSim3(tv, I);
  float out[16];

  const float i0 = I[0], i1 = I[1], i2 = I[2], i3 = I[3];
  const float i4 = I[4], i5 = I[5], i6 = I[6], i7 = I[7];
  const float i8 = I[8], i9 = I[9], i10 = I[10], i11 = I[11];
  const float i12 = I[12], i13 = I[13], i14 = I[14], i15 = I[15];

  out[0] = i0 * c0 + i1 * c4 + i2 * c8 + i3 * c12;
  out[1] = i0 * c1 + i1 * c5 + i2 * c9 + i3 * c13;
  out[2] = i0 * c2 + i1 * c6 + i2 * c10 + i3 * c14;
  out[3] = i0 * c3 + i1 * c7 + i2 * c11 + i3 * c15;
  out[4] = i4 * c0 + i5 * c4 + i6 * c8 + i7 * c12;
  out[5] = i4 * c1 + i5 * c5 + i6 * c9 + i7 * c13;
  out[6] = i4 * c2 + i5 * c6 + i6 * c10 + i7 * c14;
  out[7] = i4 * c3 + i5 * c7 + i6 * c11 + i7 * c15;
  out[8] = i8 * c0 + i9 * c4 + i10 * c8 + i11 * c12;
  out[9] = i8 * c1 + i9 * c5 + i10 * c9 + i11 * c13;
  out[10] = i8 * c2 + i9 * c6 + i10 * c10 + i11 * c14;
  out[11] = i8 * c3 + i9 * c7 + i10 * c11 + i11 * c15;
  out[12] = i12 * c0 + i13 * c4 + i14 * c8 + i15 * c12;
  out[13] = i12 * c1 + i13 * c5 + i14 * c9 + i15 * c13;
  out[14] = i12 * c2 + i13 * c6 + i14 * c10 + i15 * c14;
  out[15] = i12 * c3 + i13 * c7 + i14 * c11 + i15 * c15;
  Store16(error, out);
}

/** E = Z⁻¹ X for SL(4) (row-major 4 x 4; zeros for a singular Z). */
__device__ __forceinline__ void SL4PriorError(const float *C, const float *T, float *error) {
  // Load the measurement and the state together, then derive T^{-1} from
  // registers (LoadsBarrier keeps the compiler from splitting the loads).
  float tv[16], cv[16];
  Load16(T, tv);
  Load16(C, cv);
  LoadsBarrier(tv);
  LoadsBarrier(cv);
  const float c0 = cv[0], c1 = cv[1], c2 = cv[2], c3 = cv[3];
  const float c4 = cv[4], c5 = cv[5], c6 = cv[6], c7 = cv[7];
  const float c8 = cv[8], c9 = cv[9], c10 = cv[10], c11 = cv[11];
  const float c12 = cv[12], c13 = cv[13], c14 = cv[14], c15 = cv[15];
  // T_target^{-1}, derived from the measurement in place (zeros if singular).
  float I[16];
  if (!lie::Inv4(tv, I)) {
#pragma unroll
    for (int k = 0; k < 16; ++k) I[k] = 0.f;
  }
  float out[16];

  const float i0 = I[0], i1 = I[1], i2 = I[2], i3 = I[3];
  const float i4 = I[4], i5 = I[5], i6 = I[6], i7 = I[7];
  const float i8 = I[8], i9 = I[9], i10 = I[10], i11 = I[11];
  const float i12 = I[12], i13 = I[13], i14 = I[14], i15 = I[15];

  out[0] = i0 * c0 + i1 * c4 + i2 * c8 + i3 * c12;
  out[1] = i0 * c1 + i1 * c5 + i2 * c9 + i3 * c13;
  out[2] = i0 * c2 + i1 * c6 + i2 * c10 + i3 * c14;
  out[3] = i0 * c3 + i1 * c7 + i2 * c11 + i3 * c15;
  out[4] = i4 * c0 + i5 * c4 + i6 * c8 + i7 * c12;
  out[5] = i4 * c1 + i5 * c5 + i6 * c9 + i7 * c13;
  out[6] = i4 * c2 + i5 * c6 + i6 * c10 + i7 * c14;
  out[7] = i4 * c3 + i5 * c7 + i6 * c11 + i7 * c15;
  out[8] = i8 * c0 + i9 * c4 + i10 * c8 + i11 * c12;
  out[9] = i8 * c1 + i9 * c5 + i10 * c9 + i11 * c13;
  out[10] = i8 * c2 + i9 * c6 + i10 * c10 + i11 * c14;
  out[11] = i8 * c3 + i9 * c7 + i10 * c11 + i11 * c15;
  out[12] = i12 * c0 + i13 * c4 + i14 * c8 + i15 * c12;
  out[13] = i12 * c1 + i13 * c5 + i14 * c9 + i15 * c13;
  out[14] = i12 * c2 + i13 * c6 + i14 * c10 + i15 * c14;
  out[15] = i12 * c3 + i13 * c7 + i14 * c11 + i15 * c15;
  Store16(error, out);
}

// ---------------------------------------------------------------------------------------------
// Complete per-item Lie-group priors: residual r = Log(Z⁻¹ X) and, when J is not null, the
// Jacobian J = J_r⁻¹(r) (row-major, tangent x tangent; SL(4): the identity), written to the
// caller's memory (registers, shared memory or global). X: the state, Z: the measurement (layouts
// as above). For many items, write r and J through a shared-memory stage and store a warp's items
// coalesced (cuNLS's prior kernels do; see cunlsdx/README.md, Efficiency).
// ---------------------------------------------------------------------------------------------

/** SO(3): r 3 floats, J 3 x 3. */
__device__ __forceinline__ void SO3PriorLinearize(const float *X, const float *Z, float *r,
                                                  float *J) {
  float E[9];
  SO3PriorError(X, Z, E);
  lie::LogSO3(E, 3, r);
  if (J != nullptr) {
    const float nr[3] = {-r[0], -r[1], -r[2]};
    lie::SO3JacobianLeftInverse(nr, J, 3);
  }
}

/** SE(2): r 3 floats ([v, θ]), J 3 x 3. */
__device__ __forceinline__ void SE2PriorLinearize(const float *X, const float *Z, float *r,
                                                  float *J) {
  float E[9];
  SE2PriorError(X, Z, E);
  lie::LogSE2(E, r);
  if (J != nullptr) lie::SE2JrInv(r[0], r[1], r[2], J);
}

/** SE(3): r 6 floats ([φ, ρ]), J 6 x 6. */
__device__ __forceinline__ void SE3PriorLinearize(const float *X, const float *Z, float *r,
                                                  float *J) {
  float E[16];
  SE3PriorError(X, Z, E);
  lie::LogSE3(E, 4, r);
  if (J != nullptr) {
    const float nr[6] = {-r[0], -r[1], -r[2], -r[3], -r[4], -r[5]};
    lie::SE3JacobianLeftInverse(nr, J, 6);
  }
}

/** Sim(2): r 4 floats ([u, θ, λ]), J 4 x 4. */
__device__ __forceinline__ void Sim2PriorLinearize(const float *X, const float *Z, float *r,
                                                   float *J) {
  float E[9];
  Sim2PriorError(X, Z, E);
  lie::LogSim2(E, r);
  if (J != nullptr) lie::Sim2JrInv(r[0], r[1], r[2], r[3], J);
}

/** Sim(3): r 7 floats ([w, u, λ]), J 7 x 7. */
__device__ __forceinline__ void Sim3PriorLinearize(const float *X, const float *Z, float *r,
                                                   float *J) {
  float E[16];
  Sim3PriorError(X, Z, E);
  lie::LogSim3(E, r);
  if (J != nullptr) lie::Sim3JrInv(r, J);
}

/** SL(4): r 15 floats, J the 15 x 15 identity (the first-order Jacobian at the prior). */
__device__ __forceinline__ void SL4PriorLinearize(const float *X, const float *Z, float *r,
                                                  float *J) {
  float E[16];
  SL4PriorError(X, Z, E);
  lie::LogSL4(E, r);
  if (J != nullptr) {
    for (int k = 0; k < 225; ++k) J[k] = (k % 16 == 0) ? 1.f : 0.f;
  }
}

}  // namespace factor
}  // namespace cunlsdx
