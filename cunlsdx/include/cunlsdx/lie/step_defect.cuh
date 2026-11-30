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
 * @file step_defect.cuh
 * @brief Euler step defects of rigid-body motion: r = Log((X Exp(step))⁻¹ Y)
 * between consecutive poses X, Y (SE(2), SE(3)) with right perturbations,
 * and their Jacobians:
 *   ∂r/∂X = -J_l⁻¹(r) Ad(E⁻¹),  ∂r/∂Y = J_r⁻¹(r),  ∂r/∂step = -J_l⁻¹(r) J_r(step),
 * E = Exp(step); a dynamics factor chains ∂step/∂(its inputs) (step = dt ξ).
 * RigidBodyPoseRow is the pose row of the quadrotor and quadruped factors.
 * Device code only: compiles with NVRTC.
 */

#pragma once

#include "cunlsdx/core/memory.cuh"
#include "cunlsdx/lie/se2.cuh"
#include "cunlsdx/lie/se3.cuh"
#include "cunlsdx/lie/so3.cuh"

namespace cunlsdx {
namespace lie {

/** SE(2) step defect r = Log((X Exp(step))^{-1} Y), step = [v_x, v_y, θ]; *E = Exp(step). */
__device__ __forceinline__ void SE2StepDefect(const SE2Element &X, const SE2Element &Y,
                                              const float *step, SE2Element *E, float *r) {
  float E9[9];
  ExpSE2(step, E9);
  *E = {E9[0], E9[3], E9[2], E9[5]};
  const SE2Element D = ComposeSE2(InverseSE2Element(ComposeSE2(X, *E)), Y);
  const float D9[9] = {D.c, -D.s, D.x, D.s, D.c, D.y, 0.f, 0.f, 1.f};
  LogSE2(D9, r);
}

/**
 * The matrices of the SE(2) step defect's Jacobians (row-major 3x3):
 * J_l^{-1}(r), J_r^{-1}(r), J_r(step) and Ad(E^{-1}).
 */
struct SE2StepDefectJacobian {
  float Jl_inv[9], Jr_inv[9], Jr_step[9], Ad[9];
};

/** Fills `J` for the defect r of SE2StepDefect (E = Exp(step)). */
__device__ __forceinline__ void InitSE2StepDefectJacobian(const float *r, const float *step,
                                                          const SE2Element &E,
                                                          SE2StepDefectJacobian *J) {
  SE2JrInv(-r[0], -r[1], -r[2], J->Jl_inv);  // J_l^{-1}(r) = J_r^{-1}(-r)
  SE2JrInv(r[0], r[1], r[2], J->Jr_inv);
  SE2Jr(step[0], step[1], step[2], J->Jr_step);
  const SE2Element Ei = InverseSE2Element(E);
  const float Ad[9] = {Ei.c, -Ei.s, Ei.y, Ei.s, Ei.c, -Ei.x, 0.f, 0.f, 1.f};
#pragma unroll
  for (int k = 0; k < 9; ++k) J->Ad[k] = Ad[k];
}

/**
 * Row i of the SE(2) step defect's Jacobians: dX = ∂r_i/∂X, dstep = dt
 * ∂r_i/∂step = -dt (J_l^{-1} J_r(step))_i, dY = ∂r_i/∂Y.
 */
__device__ __forceinline__ void SE2StepDefectRow(const SE2StepDefectJacobian &J, int i, float dt,
                                                 float *dX, float *dstep, float *dY) {
  const float *l = J.Jl_inv + 3 * i;
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    dX[j] = -(l[0] * J.Ad[j] + l[1] * J.Ad[3 + j] + l[2] * J.Ad[6 + j]);
    dstep[j] = -dt * (l[0] * J.Jr_step[j] + l[1] * J.Jr_step[3 + j] + l[2] * J.Jr_step[6 + j]);
    dY[j] = J.Jr_inv[3 * i + j];
  }
}

/**
 * SE(3) step defect e = Log((X Exp(step))^{-1} Y), step = [φ, ρ]; X and Y as
 * rows 0..2 (pitch 4). E receives Exp(step) (4x4, pitch 4).
 */
__device__ __forceinline__ void SE3StepDefect(const float *X, const float *Y, const float *step,
                                              float *E, float *e) {
  float Phi[16], Phi_inv[16], D[16];
  ExpSE3(step, E, 4);
  ComposeSE3(X, E, Phi);
  InverseSE3(Phi, 4, Phi_inv);
  ComposeSE3(Phi_inv, Y, D);
  LogSE3(D, 4, e);
}

/**
 * The matrices of the SE(3) step defect's Jacobians: J_l^{-1}(e), J_r^{-1}(e),
 * J_r(step) (6x6 each) and E^{-1} (4x4); all row-major.
 */
struct SE3StepDefectJacobian {
  float Jl_inv[36], Jr_inv[36], Jr_step[36], E_inv[16];
};

/** Fills `J` for the defect e of SE3StepDefect (E = Exp(step), pitch 4). */
__device__ __forceinline__ void InitSE3StepDefectJacobian(const float *e, const float *step,
                                                          const float *E,
                                                          SE3StepDefectJacobian *J) {
  SE3JacobianLeftInverse(e, J->Jl_inv, 6);
  float m[6];
#pragma unroll
  for (int i = 0; i < 6; ++i) m[i] = -e[i];
  SE3JacobianLeftInverse(m, J->Jr_inv, 6);  // J_r^{-1}(e) = J_l^{-1}(-e)
#pragma unroll
  for (int i = 0; i < 6; ++i) m[i] = -step[i];
  SE3JacobianLeft(m, J->Jr_step, 6);  // J_r(step) = J_l(-step)
  InverseSE3(E, 4, J->E_inv);
}

/**
 * For row i of J_l^{-1}(e): lad = (J_l^{-1} Ad(E^{-1}))_i and lj = (J_l^{-1}
 * J_r(step))_i, so ∂e_i/∂X = -lad and ∂e_i/∂step = -lj. Unused entries of
 * lj are eliminated by the compiler.
 */
__device__ __forceinline__ void SE3StepDefectRow(const SE3StepDefectJacobian &J, int i, float *lad,
                                                 float *lj) {
  const float *l = J.Jl_inv + i * 6;
#pragma unroll
  for (int j = 0; j < 6; ++j) {
    lad[j] = 0.f;
    lj[j] = 0.f;
  }
#pragma unroll
  for (int k = 0; k < 6; ++k) {
    float ad[6];
    AdjointSE3RowFromTransform(J.E_inv, 4, k, ad);
#pragma unroll
    for (int j = 0; j < 6; ++j) {
      lad[j] += l[k] * ad[j];
      lj[j] += l[k] * J.Jr_step[k * 6 + j];
    }
  }
}

/**
 * Pose row i (0..5) of the rigid-body Euler defect of the quadrotor and
 * quadruped factors: e = Log((T Exp(dt ξ))^{-1} T_next), ξ = [ω; ρ], ρ = Rᵀ v
 * (world velocity v, body rates ω):
 *   ∂e/∂T = -J_l^{-1} (Ad(E^{-1}) + dt J_r ∂ξ/∂δT) with ∂ξ_ρ/∂δφ = [ρ]x (columns 0..5);
 *   ∂e/∂v = -dt J_l^{-1} J_r[:, 3:6] Rᵀ (columns 6..8);
 *   ∂e/∂ω = -dt J_l^{-1} J_r[:, 0:3] (columns 9..11);
 *   ∂e/∂T_next = J_r^{-1}(e) (columns kNextPoseColumn..+5).
 * R is the rotation of T (rows 0..2, pitch 4). Every other column of `row` is set to zero.
 */
template <int kColumns, int kNextPoseColumn>
__device__ __forceinline__ void RigidBodyPoseRow(const SE3StepDefectJacobian &J, int i, float dt,
                                                 const float *R, const float *rho,
                                                 float (&row)[kColumns]) {
  float lad[6], lj[6];
  SE3StepDefectRow(J, i, lad, lj);
  const float *ar = lj + 3;  // (l J_r)[3:6], against ∂ξ_ρ
#pragma unroll
  for (int j = 0; j < kColumns; ++j) row[j] = 0.f;
  row[0] = -(lad[0] + dt * (ar[1] * rho[2] - ar[2] * rho[1]));
  row[1] = -(lad[1] + dt * (ar[2] * rho[0] - ar[0] * rho[2]));
  row[2] = -(lad[2] + dt * (ar[0] * rho[1] - ar[1] * rho[0]));
  row[3] = -lad[3];
  row[4] = -lad[4];
  row[5] = -lad[5];
#pragma unroll
  for (int j = 0; j < 3; ++j) {
    row[6 + j] = -dt * (ar[0] * R[j * 4] + ar[1] * R[j * 4 + 1] + ar[2] * R[j * 4 + 2]);
    row[9 + j] = -dt * lj[j];
  }
#pragma unroll
  for (int j = 0; j < 6; ++j) row[kNextPoseColumn + j] = J.Jr_inv[i * 6 + j];
}

}  // namespace lie
}  // namespace cunlsdx
