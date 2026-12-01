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
 * @file dynamics.cuh
 * @brief Dynamics factors between consecutive knots k and k+1 of a trajectory, with
 * a time step dt per factor (`time_steps[f]`). Device code only: compiles with NVRTC.
 *
 * Step models (SE(2)/SE(3)/SO(3) kinematics, differential drive, kinematic bicycle): one thread
 * per item; `Item` writes the item's residual and Jacobian to a per-thread output row `o`, which
 * the calling kernel stages in shared memory and writes with coalesced stores. Rigid-body models
 * (quadrotor, quadruped): one warp per 32 items; `Warp` writes through a per-warp staging buffer.
 *
 * Pose residuals are step defects e = Log((X_k Exp(dt ξ))⁻¹ X_{k+1}) on the right-perturbed
 * tangent ([v, θ] for SE(2), [φ, ρ] for SE(3)). Jacobian columns follow the item's states in
 * order (FactorItems layout, cunlsdx/core/items.h).
 */

#pragma once

#include "cunlsdx/core/items.h"
#include "cunlsdx/core/memory.cuh"
#include "cunlsdx/lie/lie.cuh"

namespace cunlsdx {
namespace factor {

/**
 * SE(2) kinematics: r = Log((X_k Exp(dt ξ_k))⁻¹ X_{k+1}) (3 rows). States X_k (SE(2), 9 floats),
 * ξ_k (twist [v_x, v_y, ω], 3 floats), X_{k+1}.
 */
struct SE2Kinematics {
  static constexpr int kStates = 3;           ///< states per item
  static constexpr int kRows = 3;             ///< residual rows
  static constexpr int kColumns = 3 + 3 + 3;  ///< X_k, ξ_k, X_{k+1}

  /**
   * Item body: `states` the item's 3 state pointers, `time_step` its dt. Writes the residual to
   * o[0, kRows) and, with kJacobian, the row-major kRows x kColumns Jacobian to o[kRows, ...).
   */
  template <bool kJacobian>
  __device__ __forceinline__ void Item(float const *const *states, const float *time_step,
                                       float *o) const {
    const lie::SE2Element X = lie::LoadSE2Element(states[0]);
    const float *xi = states[1];
    const lie::SE2Element Y = lie::LoadSE2Element(states[2]);
    const float dt = LoadReadOnly(time_step);
    const float step[3] = {dt * LoadReadOnly(xi), dt * LoadReadOnly(xi + 1),
                           dt * LoadReadOnly(xi + 2)};
    lie::SE2Element E;
    float res[3];
    lie::SE2StepDefect(X, Y, step, &E, res);

    o[0] = res[0];
    o[1] = res[1];
    o[2] = res[2];

    if constexpr (kJacobian) {
      // ∂r/∂X_k = -J_l⁻¹(r) Ad(E⁻¹); ∂r/∂ξ = -dt J_l⁻¹(r) J_r(step); ∂r/∂X_{k+1} = J_r⁻¹(r).
      lie::SE2StepDefectJacobian J;
      lie::InitSE2StepDefectJacobian(res, step, E, &J);
#pragma unroll
      for (int i = 0; i < 3; ++i) {
        float *row = o + kRows + i * kColumns;
        lie::SE2StepDefectRow(J, i, dt, row, row + 3, row + 6);
      }
    }
  }
};

/**
 * SE(2) differential drive: the SE(2) kinematics defect with ξ = [r (ω_R + ω_L) / 2, 0,
 * r (ω_R - ω_L) / b] (3 rows). States T_k (SE(2)), u_k = [ω_L, ω_R] (2 floats), T_{k+1}.
 */
struct SE2DifferentialDrive {
  static constexpr int kStates = 3;           ///< states per item
  static constexpr int kRows = 3;             ///< residual rows
  static constexpr int kColumns = 3 + 2 + 3;  ///< T_k, u_k, T_{k+1}
  float wheel_radius;                         ///< wheel radius r
  float track_width;                          ///< track width b

  /**
   * Item body: `states` the item's 3 state pointers, `time_step` its dt. Writes the residual to
   * o[0, kRows) and, with kJacobian, the row-major kRows x kColumns Jacobian to o[kRows, ...).
   */
  template <bool kJacobian>
  __device__ __forceinline__ void Item(float const *const *states, const float *time_step,
                                       float *o) const {
    const lie::SE2Element X = lie::LoadSE2Element(states[0]);
    const float *u = states[1];
    const lie::SE2Element Y = lie::LoadSE2Element(states[2]);
    const float dt = LoadReadOnly(time_step);
    const float wl = LoadReadOnly(u), wr = LoadReadOnly(u + 1);
    const float r = wheel_radius, b = track_width;

    // Step dt ξ, ξ = [r (ω_R + ω_L) / 2, 0, r (ω_R - ω_L) / b], and the defect.
    const float step[3] = {dt * 0.5f * r * (wr + wl), 0.f, dt * r / b * (wr - wl)};
    lie::SE2Element E;
    float res[3];
    lie::SE2StepDefect(X, Y, step, &E, res);

    o[0] = res[0];
    o[1] = res[1];
    o[2] = res[2];

    if constexpr (kJacobian) {
      // Step defect rows (lie::SE2StepDefectRow), with
      // ∂ξ/∂u = [[r/2, r/2], [0, 0], [-r/b, r/b]].
      lie::SE2StepDefectJacobian J;
      lie::InitSE2StepDefectJacobian(res, step, E, &J);
      const float half_r = 0.5f * r, r_over_b = r / b;
#pragma unroll
      for (int i = 0; i < 3; ++i) {
        float *row = o + kRows + i * kColumns;
        float m[3];
        lie::SE2StepDefectRow(J, i, dt, row, m, row + 5);
        row[3] = m[0] * half_r - m[2] * r_over_b;
        row[4] = m[0] * half_r + m[2] * r_over_b;
      }
    }
  }
};

/**
 * SE(2) kinematic bicycle: pose defect with ξ = [v, 0, v tan δ / L] (3 rows), then Euler rows
 * z_{k+1} - z_k - dt u_k (2 rows). States T_k (SE(2)), z_k = [v, δ], u_k = [a, δ̇], T_{k+1},
 * z_{k+1}.
 */
struct SE2KinematicBicycle {
  static constexpr int kStates = 5;                   ///< states per item
  static constexpr int kRows = 5;                     ///< residual rows
  static constexpr int kColumns = 3 + 2 + 2 + 3 + 2;  ///< T_k, z_k, u_k, T_{k+1}, z_{k+1}
  float wheelbase;                                    ///< wheelbase L

  /**
   * Item body: `states` the item's 5 state pointers, `time_step` its dt. Writes the residual to
   * o[0, kRows) and, with kJacobian, the row-major kRows x kColumns Jacobian to o[kRows, ...).
   */
  template <bool kJacobian>
  __device__ __forceinline__ void Item(float const *const *states, const float *time_step,
                                       float *o) const {
    const lie::SE2Element X = lie::LoadSE2Element(states[0]);
    const float *z = states[1];
    const float *u = states[2];
    const lie::SE2Element Y = lie::LoadSE2Element(states[3]);
    const float *z_next = states[4];
    const float dt = LoadReadOnly(time_step);
    const float v = LoadReadOnly(z), tan_delta = tanf(LoadReadOnly(z + 1));
    const float a = LoadReadOnly(u), steer_rate = LoadReadOnly(u + 1);

    // Pose: step dt ξ with ξ = [v, 0, v tan δ / L]. Speed and steering: Euler.
    const float step[3] = {dt * v, 0.f, dt * v * tan_delta / wheelbase};
    lie::SE2Element E;
    float res[3];
    lie::SE2StepDefect(X, Y, step, &E, res);

    o[0] = res[0];
    o[1] = res[1];
    o[2] = res[2];
    o[3] = LoadReadOnly(z_next) - v - dt * a;
    o[4] = LoadReadOnly(z_next + 1) - LoadReadOnly(z + 1) - dt * steer_rate;

    if constexpr (kJacobian) {
      // Pose rows: step defect rows (lie::SE2StepDefectRow) with
      // ∂ξ/∂z = [[1, 0], [0, 0], [tan δ / L, v (1 + tan² δ) / L]]; nothing on u_k
      // and z_{k+1}.
      lie::SE2StepDefectJacobian J;
      lie::InitSE2StepDefectJacobian(res, step, E, &J);
      const float dw_dv = tan_delta / wheelbase;
      const float dw_ddelta = v * (1.f + tan_delta * tan_delta) / wheelbase;
#pragma unroll
      for (int i = 0; i < 3; ++i) {
        float *row = o + kRows + i * kColumns;
        float m[3];
        lie::SE2StepDefectRow(J, i, dt, row, m, row + 7);
        row[3] = m[0] + m[2] * dw_dv;
        row[4] = m[2] * dw_ddelta;
        row[5] = 0.f;
        row[6] = 0.f;
        row[10] = 0.f;
        row[11] = 0.f;
      }
      // Speed and steering rows: z_{k+1} - z_k - dt u_k.
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        float *row = o + kRows + (3 + i) * kColumns;
#pragma unroll
        for (int j = 0; j < kColumns; ++j) row[j] = 0.f;
        row[3 + i] = -1.f;
        row[5 + i] = -dt;
        row[10 + i] = 1.f;
      }
    }
  }
};

/**
 * SE(3) kinematics: e = Log((T_k Exp(dt ξ_k))⁻¹ T_{k+1}) (6 rows, [φ, ρ]). States T_k (SE(3), 16
 * floats), ξ_k (twist, 6 floats), T_{k+1}.
 */
struct SE3Kinematics {
  static constexpr int kStates = 3;           ///< states per item
  static constexpr int kRows = 6;             ///< residual rows
  static constexpr int kColumns = 6 + 6 + 6;  ///< T_k, ξ_k, T_{k+1}

  /**
   * Item body: `states` the item's 3 state pointers, `time_step` its dt. Writes the residual to
   * o[0, kRows) and, with kJacobian, the row-major kRows x kColumns Jacobian to o[kRows, ...).
   */
  template <bool kJacobian>
  __device__ __forceinline__ void Item(float const *const *states, const float *time_step,
                                       float *o) const {
    float X[12], Y[12];
    lie::LoadSE3Rows(states[0], X);
    const float *xi = states[1];
    lie::LoadSE3Rows(states[2], Y);
    const float dt = LoadReadOnly(time_step);
    float step[6];
#pragma unroll
    for (int i = 0; i < 6; ++i) step[i] = dt * LoadReadOnly(xi + i);

    float E[16], e[6];
    lie::SE3StepDefect(X, Y, step, E, e);

#pragma unroll
    for (int i = 0; i < kRows; ++i) o[i] = e[i];

    if constexpr (kJacobian) {
      // ∂e/∂T_k = -J_l⁻¹(e) Ad(E⁻¹); ∂e/∂ξ = -dt J_l⁻¹(e) J_r(step);
      // ∂e/∂T_{k+1} = J_r⁻¹(e) = J_l⁻¹(-e).
      lie::SE3StepDefectJacobian J;
      lie::InitSE3StepDefectJacobian(e, step, E, &J);
#pragma unroll
      for (int i = 0; i < kRows; ++i) {
        float *row = o + kRows + i * kColumns;
        float lad[6], lj[6];
        lie::SE3StepDefectRow(J, i, lad, lj);
#pragma unroll
        for (int j = 0; j < 6; ++j) {
          row[j] = -lad[j];
          row[6 + j] = -dt * lj[j];
          row[12 + j] = J.Jr_inv[i * 6 + j];
        }
      }
    }
  }
};

/**
 * SE(3) differential drive: rows 2..5 of the SE(3) step defect with ξ = [0, 0, ω, v, 0, 0],
 * ω = r (ω_R - ω_L) / b, v = r (ω_R + ω_L) / 2 (4 rows). States T_k (SE(3)), u_k = [ω_L, ω_R],
 * T_{k+1}.
 */
struct SE3DifferentialDrive {
  static constexpr int kStates = 3;           ///< states per item
  static constexpr int kRows = 4;             ///< residual rows
  static constexpr int kColumns = 6 + 2 + 6;  ///< T_k, u_k, T_{k+1}
  float wheel_radius;                         ///< wheel radius r
  float track_width;                          ///< track width b

  /**
   * Item body: `states` the item's 3 state pointers, `time_step` its dt. Writes the residual to
   * o[0, kRows) and, with kJacobian, the row-major kRows x kColumns Jacobian to o[kRows, ...).
   */
  template <bool kJacobian>
  __device__ __forceinline__ void Item(float const *const *states, const float *time_step,
                                       float *o) const {
    float X[12], Y[12];
    lie::LoadSE3Rows(states[0], X);
    const float *u = states[1];
    lie::LoadSE3Rows(states[2], Y);
    const float dt = LoadReadOnly(time_step);
    const float wl = LoadReadOnly(u), wr = LoadReadOnly(u + 1);
    const float r = wheel_radius, b = track_width;

    // Step dt ξ, ξ = [0, 0, ω, v, 0, 0], and e = Log((X Exp(dt ξ))⁻¹ Y).
    const float step[6] = {0.f, 0.f, dt * r / b * (wr - wl), dt * 0.5f * r * (wr + wl), 0.f, 0.f};
    float E[16], e[6];
    lie::SE3StepDefect(X, Y, step, E, e);

#pragma unroll
    for (int i = 0; i < kRows; ++i) o[i] = e[2 + i];

    if constexpr (kJacobian) {
      // Full-row Jacobians, rows 2..5 of the step defect (lie::SE3StepDefectRow),
      // with ∂ξ/∂u: ξ_2 = ω = (r/b)(ω_R - ω_L), ξ_3 = v = (r/2)(ω_R + ω_L).
      lie::SE3StepDefectJacobian J;
      lie::InitSE3StepDefectJacobian(e, step, E, &J);
      const float half_r = 0.5f * r, r_over_b = r / b;
#pragma unroll
      for (int i = 0; i < kRows; ++i) {
        float *row = o + kRows + i * kColumns;
        float lad[6], lj[6];
        lie::SE3StepDefectRow(J, 2 + i, lad, lj);
        const float m2 = -dt * lj[2], m3 = -dt * lj[3];  // ∂e/∂ξ_2, ∂e/∂ξ_3 times dt
#pragma unroll
        for (int j = 0; j < 6; ++j) {
          row[j] = -lad[j];
          row[8 + j] = J.Jr_inv[(2 + i) * 6 + j];
        }
        row[6] = -m2 * r_over_b + m3 * half_r;
        row[7] = m2 * r_over_b + m3 * half_r;
      }
    }
  }
};

/**
 * SE(3) kinematic bicycle: rows 2..5 of the SE(3) step defect with ξ = [0, 0, v tan δ / L, v, 0,
 * 0] (4 rows), then Euler rows z_{k+1} - z_k - dt u_k (2 rows). States T_k (SE(3)), z_k = [v, δ],
 * u_k = [a, δ̇], T_{k+1}, z_{k+1}.
 */
struct SE3KinematicBicycle {
  static constexpr int kStates = 5;                   ///< states per item
  static constexpr int kRows = 6;                     ///< residual rows
  static constexpr int kColumns = 6 + 2 + 2 + 6 + 2;  ///< T_k, z_k, u_k, T_{k+1}, z_{k+1}
  float wheelbase;                                    ///< wheelbase L

  /**
   * Item body: `states` the item's 5 state pointers, `time_step` its dt. Writes the residual to
   * o[0, kRows) and, with kJacobian, the row-major kRows x kColumns Jacobian to o[kRows, ...).
   */
  template <bool kJacobian>
  __device__ __forceinline__ void Item(float const *const *states, const float *time_step,
                                       float *o) const {
    float X[12], Y[12];
    lie::LoadSE3Rows(states[0], X);
    const float *z = states[1];
    const float *u = states[2];
    lie::LoadSE3Rows(states[3], Y);
    const float *z_next = states[4];
    const float dt = LoadReadOnly(time_step);
    const float v = LoadReadOnly(z), delta = LoadReadOnly(z + 1), tan_delta = tanf(delta);

    // Pose: step dt ξ, ξ = [0, 0, v tan δ / L, v, 0, 0]. Speed and steering: Euler.
    const float step[6] = {0.f, 0.f, dt * v * tan_delta / wheelbase, dt * v, 0.f, 0.f};
    float E[16], e[6];
    lie::SE3StepDefect(X, Y, step, E, e);

#pragma unroll
    for (int i = 0; i < 4; ++i) o[i] = e[2 + i];
    o[4] = LoadReadOnly(z_next) - v - dt * LoadReadOnly(u);
    o[5] = LoadReadOnly(z_next + 1) - delta - dt * LoadReadOnly(u + 1);

    if constexpr (kJacobian) {
      // Pose rows: rows 2..5 of the step defect (lie::SE3StepDefectRow) with
      // ∂ξ/∂z: ξ_2 = v tan δ / L, ξ_3 = v; nothing on u, z_{k+1}.
      lie::SE3StepDefectJacobian J;
      lie::InitSE3StepDefectJacobian(e, step, E, &J);
      const float dw_dv = tan_delta / wheelbase;
      const float dw_ddelta = v * (1.f + tan_delta * tan_delta) / wheelbase;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float *row = o + kRows + i * kColumns;
        float lad[6], lj[6];
        lie::SE3StepDefectRow(J, 2 + i, lad, lj);
        const float m2 = -dt * lj[2], m3 = -dt * lj[3];  // ∂e/∂ξ_2, ∂e/∂ξ_3 times dt
#pragma unroll
        for (int j = 0; j < 6; ++j) {
          row[j] = -lad[j];
          row[10 + j] = J.Jr_inv[(2 + i) * 6 + j];
        }
        row[6] = m2 * dw_dv + m3;
        row[7] = m2 * dw_ddelta;
        row[8] = 0.f;
        row[9] = 0.f;
        row[16] = 0.f;
        row[17] = 0.f;
      }
      // Speed and steering rows: z_{k+1} - z_k - dt u_k.
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        float *row = o + kRows + (4 + i) * kColumns;
#pragma unroll
        for (int j = 0; j < kColumns; ++j) row[j] = 0.f;
        row[6 + i] = -1.f;
        row[8 + i] = -dt;
        row[16 + i] = 1.f;
      }
    }
  }
};

/**
 * SO(3) kinematics: r = Log((R_k Exp(dt ω_k))ᵀ R_{k+1}) (3 rows). States R_k (SO(3), 9 floats),
 * ω_k (3 floats), R_{k+1}.
 */
struct SO3Kinematics {
  static constexpr int kStates = 3;           ///< states per item
  static constexpr int kRows = 3;             ///< residual rows
  static constexpr int kColumns = 3 + 3 + 3;  ///< R_k, ω_k, R_{k+1}

  /**
   * Item body: `states` the item's 3 state pointers, `time_step` its dt. Writes the residual to
   * o[0, kRows) and, with kJacobian, the row-major kRows x kColumns Jacobian to o[kRows, ...).
   */
  template <bool kJacobian>
  __device__ __forceinline__ void Item(float const *const *states, const float *time_step,
                                       float *o) const {
    const float *Rk = states[0];
    const float *w = states[1];
    const float *Rn = states[2];
    float X[9], Y[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) {
      X[i] = LoadReadOnly(Rk + i);
      Y[i] = LoadReadOnly(Rn + i);
    }
    const float dt = LoadReadOnly(time_step);
    const float step[3] = {dt * LoadReadOnly(w), dt * LoadReadOnly(w + 1),
                           dt * LoadReadOnly(w + 2)};

    // r = Log((X E)ᵀ Y) with E = Exp(step).
    float E[9], Phi[9], D[9], res[3];
    lie::ExpSO3(step, E, 3);
    lie::MatMul3x3(X, E, Phi);
#pragma unroll
    for (int i = 0; i < 3; ++i)
#pragma unroll
      for (int j = 0; j < 3; ++j)
        D[i * 3 + j] = Phi[i] * Y[j] + Phi[3 + i] * Y[3 + j] + Phi[6 + i] * Y[6 + j];
    lie::LogSO3(D, 3, res);

    o[0] = res[0];
    o[1] = res[1];
    o[2] = res[2];

    if constexpr (kJacobian) {
      // ∂r/∂R_k = -J_l⁻¹(r) Eᵀ (Ad(E⁻¹) = Eᵀ); ∂r/∂ω = -dt J_l⁻¹(r) J_r(step);
      // ∂r/∂R_{k+1} = J_r⁻¹(r) = J_l⁻¹(-r).
      float Jl_inv[9], Jr_inv[9], Jr_step[9];
      lie::SO3JacobianLeftInverse(res, Jl_inv, 3);
      const float minus_r[3] = {-res[0], -res[1], -res[2]};
      lie::SO3JacobianLeftInverse(minus_r, Jr_inv, 3);
      const float minus_step[3] = {-step[0], -step[1], -step[2]};
      lie::SO3JacobianLeft(minus_step, Jr_step, 3);
#pragma unroll
      for (int i = 0; i < 3; ++i) {
        float *row = o + kRows + i * kColumns;
        const float *l = Jl_inv + 3 * i;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
          // (l Eᵀ)_j = Σ_k l_k E[j][k]
          row[j] = -(l[0] * E[j * 3] + l[1] * E[j * 3 + 1] + l[2] * E[j * 3 + 2]);
          row[3 + j] = -dt * (l[0] * Jr_step[j] + l[1] * Jr_step[3 + j] + l[2] * Jr_step[6 + j]);
          row[6 + j] = Jr_inv[3 * i + j];
        }
      }
    }
  }
};

/**
 * @brief Physical parameters of a quadrotor in X configuration (same layout as cuNLS's
 * QuadrotorParameters). Rotor i sits at a (s_x, s_y), a = arm_length / √2, (s_x, s_y) = (+1, -1),
 * (-1, +1), (+1, +1), (-1, -1) for i = 0..3; rotors 0 and 1 exert the yaw torque -k_m f_i, rotors
 * 2 and 3 +k_m f_i.
 */
struct QuadrotorParameters {
  float mass;                ///< m [kg]
  float inertia[3];          ///< diagonal body inertia (J_x, J_y, J_z) [kg m²]
  float arm_length;          ///< rotor distance from the center [m]
  float torque_coefficient;  ///< k_m: yaw reaction torque per thrust [m]
  float linear_drag;         ///< D: v̇ gets -D v [1/s]
  float gravity;             ///< g [m/s²], along -z of the world frame
};

/**
 * Quadrotor rigid-body dynamics, rotor thrusts as controls: the SE(3) step defect with
 * ξ = [ω; Rᵀ v] (6 rows), then the Euler rows of v̇ = R e₃ Σf / m - D v - g e₃ (3 rows) and
 * J ω̇ = τ(f) - ω × J ω (3 rows). States T_k (SE(3)), v_k, ω_k (3 each), f_k (4 thrusts),
 * T_{k+1}, v_{k+1}, ω_{k+1}.
 */
struct Quadrotor {
  static constexpr int kStates = 7;  ///< states per item
  static constexpr int kRows = 12;   ///< residual rows
  static constexpr int kColumns =
      6 + 3 + 3 + 4 + 6 + 3 + 3;  ///< T_k, v_k, ω_k, f_k, T_{k+1}, v_{k+1}, ω_{k+1}
  static constexpr int kRowStride = kColumns + 1;  ///< staging row stride (29: odd)
  QuadrotorParameters prm;                         ///< the vehicle

  /**
   * Warp body: lane `lane` of the warp whose first item is `warp_first` evaluates item
   * warp_first + lane (when it exists) and the warp writes its residuals and, with kJacobian,
   * its Jacobians row by row through `stage` (32 x kRowStride floats of shared memory per warp,
   * coalesced stores). `items` gives num_items and the factor index; `state_pointers`,
   * `residuals` and `jacobians` are those of `items` (passed separately so the caller's kernel
   * can restrict-qualify them). Whole-warp call: every lane of the warp must call it.
   */
  template <bool kJacobian>
  __device__ __forceinline__ void Warp(const FactorItems &items, const float *time_steps,
                                       float const *const *state_pointers, float *residuals,
                                       float *jacobians, int warp_first, int lane,
                                       float *stage) const {
    const int count = min(32, items.num_items - warp_first);
    if (count <= 0) return;  // whole warp past the end
    const int t = warp_first + lane;
    const bool valid = lane < count;

    // --- Inputs (zeros for lanes past the end; their outputs are not written) ---
    float X[16] = {}, Y[16] = {}, v[3] = {}, w[3] = {}, f[4] = {}, vn[3] = {}, wn[3] = {};
    float dt = 0.f;
    if (valid) {
      const int fi = items.Factor(t);
      float const *const *s = state_pointers + 7 * static_cast<size_t>(t);
      lie::LoadSE3Rows(s[0], X);
      lie::LoadSE3Rows(s[4], Y);
#pragma unroll
      for (int i = 0; i < 3; ++i) {
        v[i] = LoadReadOnly(s[1] + i);
        w[i] = LoadReadOnly(s[2] + i);
        vn[i] = LoadReadOnly(s[5] + i);
        wn[i] = LoadReadOnly(s[6] + i);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) f[i] = LoadReadOnly(s[3] + i);
      dt = LoadReadOnly(time_steps + fi);
    } else {
      X[0] = X[5] = X[10] = Y[0] = Y[5] = Y[10] = 1.f;
    }
    const float *R = X;  // rows 0..2, pitch 4

    // --- Residual ---
    // Pose twist ξ = [ω; Rᵀ v] (Ṫ = T ξ^ gives ṗ = v, Ṙ = R ω^).
    float rho[3];
#pragma unroll
    for (int i = 0; i < 3; ++i) rho[i] = R[i] * v[0] + R[4 + i] * v[1] + R[8 + i] * v[2];
    const float step[6] = {dt * w[0], dt * w[1], dt * w[2], dt * rho[0], dt * rho[1], dt * rho[2]};
    float E[16], e[6];
    lie::SE3StepDefect(X, Y, step, E, e);

    const float inv_m = 1.f / prm.mass;
    const float thrust = f[0] + f[1] + f[2] + f[3];
    const float a = prm.arm_length * 0.70710678f;  // arm / √2
    const float km = prm.torque_coefficient;
    // τ = Σ_i [y_i f_i, -x_i f_i, σ_i k_m f_i] for the X layout of QuadrotorParameters.
    const float tau[3] = {a * (-f[0] + f[1] + f[2] - f[3]), a * (-f[0] + f[1] - f[2] + f[3]),
                          km * (-f[0] - f[1] + f[2] + f[3])};
    const float J[3] = {prm.inertia[0], prm.inertia[1], prm.inertia[2]};
    const float Jw[3] = {J[0] * w[0], J[1] * w[1], J[2] * w[2]};
    const float gyro[3] = {w[1] * Jw[2] - w[2] * Jw[1], w[2] * Jw[0] - w[0] * Jw[2],
                           w[0] * Jw[1] - w[1] * Jw[0]};  // ω × J ω

    float res[kRows];
#pragma unroll
    for (int i = 0; i < 6; ++i) res[i] = e[i];
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      const float accel =
          R[i * 4 + 2] * thrust * inv_m - prm.linear_drag * v[i] - (i == 2 ? prm.gravity : 0.f);
      res[6 + i] = vn[i] - v[i] - dt * accel;
      res[9 + i] = wn[i] - w[i] - dt * (tau[i] - gyro[i]) / J[i];
    }
    WriteWarpRows<kColumns, kRowStride>(stage, lane, res, kRows, count,
                                        residuals + static_cast<size_t>(warp_first) * kRows, kRows);
    if constexpr (!kJacobian) return;

    // --- Jacobian, one row at a time ---
    lie::SE3StepDefectJacobian Jd;
    lie::InitSE3StepDefectJacobian(e, step, E, &Jd);
    float *jac_base = jacobians + static_cast<size_t>(warp_first) * kRows * kColumns;
    float row[kColumns];

    // Pose rows (lie::RigidBodyPoseRow): ∂e/∂T_k, ∂e/∂v, ∂e/∂ω and ∂e/∂T_{k+1};
    // no thrust dependence.
#pragma unroll
    for (int i = 0; i < 6; ++i) {
      lie::RigidBodyPoseRow<kColumns, 16>(Jd, i, dt, R, rho, row);
      WriteWarpRows<kColumns, kRowStride>(stage, lane, row, kColumns, count,
                                          jac_base + i * kColumns, kRows * kColumns);
    }

    // Velocity rows: ∂/∂δφ = dt (Σf/m) R [e₃]x = dt (Σf/m) [R[:,1], -R[:,0], 0];
    // ∂/∂v = -(1 - dt D) I; ∂/∂f_k = -dt R[:,2] / m; ∂/∂v_{k+1} = I.
#pragma unroll
    for (int i = 0; i < 3; ++i) {
#pragma unroll
      for (int j = 0; j < kColumns; ++j) row[j] = 0.f;
      const float s = dt * thrust * inv_m;
      row[0] = s * R[i * 4 + 1];
      row[1] = -s * R[i * 4 + 0];
      row[6 + i] = -(1.f - dt * prm.linear_drag);
#pragma unroll
      for (int k = 0; k < 4; ++k) row[12 + k] = -dt * R[i * 4 + 2] * inv_m;
      row[22 + i] = 1.f;
      WriteWarpRows<kColumns, kRowStride>(stage, lane, row, kColumns, count,
                                          jac_base + (6 + i) * kColumns, kRows * kColumns);
    }

    // Rate rows: ∂/∂ω = -I + dt J⁻¹ ([ω]x J - [Jω]x); ∂/∂f = -dt J⁻¹ M_τ; ∂/∂ω_{k+1} = I.
    const float W[9] = {0.f, -w[2], w[1], w[2], 0.f, -w[0], -w[1], w[0], 0.f};
    const float V[9] = {0.f, -Jw[2], Jw[1], Jw[2], 0.f, -Jw[0], -Jw[1], Jw[0], 0.f};
    const float M_tau[12] = {-a, a, a, -a, -a, a, -a, a, -km, -km, km, km};
#pragma unroll
    for (int i = 0; i < 3; ++i) {
#pragma unroll
      for (int j = 0; j < kColumns; ++j) row[j] = 0.f;
      const float s = dt / J[i];
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        row[9 + j] = (i == j ? -1.f : 0.f) + s * (W[i * 3 + j] * J[j] - V[i * 3 + j]);
        row[25 + j] = i == j ? 1.f : 0.f;
      }
#pragma unroll
      for (int k = 0; k < 4; ++k) row[12 + k] = -s * M_tau[i * 4 + k];
      WriteWarpRows<kColumns, kRowStride>(stage, lane, row, kColumns, count,
                                          jac_base + (9 + i) * kColumns, kRows * kColumns);
    }
  }
};

/** @brief Physical parameters of the single-rigid-body quadruped (same layout as cuNLS's). */
struct QuadrupedParameters {
  float mass;        ///< m [kg]
  float inertia[3];  ///< diagonal body inertia (J_x, J_y, J_z) [kg m²]
  float gravity;     ///< g [m/s²], along -z of the world frame
};

/**
 * Single-rigid-body quadruped with foot forces as controls: the SE(3) step defect with
 * ξ = [ω; Rᵀ v] (6 rows), then the Euler rows of m v̇ = Σ s_i f_i - m g e₃ (3 rows) and
 * J ω̇ = Rᵀ Σ s_i (p_i - p) × f_i - ω × J ω (3 rows). Per factor f: contacts[4 f + i] = s_i
 * and foot_positions[12 f + 3 i + j] = p_i (world). States T_k (SE(3)), v_k, ω_k (3 each),
 * F_k (4 x 3 forces), T_{k+1}, v_{k+1}, ω_{k+1}.
 */
struct Quadruped {
  static constexpr int kStates = 7;  ///< states per item
  static constexpr int kRows = 12;   ///< residual rows
  static constexpr int kColumns =
      6 + 3 + 3 + 12 + 6 + 3 + 3;  ///< T_k, v_k, ω_k, F_k, T_{k+1}, v_{k+1}, ω_{k+1}
  static constexpr int kRowStride = kColumns + 1;  ///< staging row stride (37: odd)
  const float *contacts;                           ///< 4 contact flags per factor
  const float *foot_positions;                     ///< 4 world foot positions per factor
  QuadrupedParameters prm;                         ///< the robot

  /** a × b */
  __device__ __forceinline__ static void Cross(const float *a, const float *b, float *c) {
    c[0] = a[1] * b[2] - a[2] * b[1];
    c[1] = a[2] * b[0] - a[0] * b[2];
    c[2] = a[0] * b[1] - a[1] * b[0];
  }

  /**
   * Warp body: lane `lane` of the warp whose first item is `warp_first` evaluates item
   * warp_first + lane (when it exists) and the warp writes its residuals and, with kJacobian,
   * its Jacobians row by row through `stage` (32 x kRowStride floats of shared memory per warp,
   * coalesced stores). `items` gives num_items and the factor index; `state_pointers`,
   * `residuals` and `jacobians` are those of `items` (passed separately so the caller's kernel
   * can restrict-qualify them). Whole-warp call: every lane of the warp must call it.
   */
  template <bool kJacobian>
  __device__ __forceinline__ void Warp(const FactorItems &items, const float *time_steps,
                                       float const *const *state_pointers, float *residuals,
                                       float *jacobians, int warp_first, int lane,
                                       float *stage) const {
    const int count = min(32, items.num_items - warp_first);
    if (count <= 0) return;  // whole warp past the end
    const int t = warp_first + lane;
    const bool valid = lane < count;

    // --- Inputs (zeros for lanes past the end; their outputs are not written) ---
    float X[16] = {}, Y[16] = {}, v[3] = {}, w[3] = {}, F[12] = {}, vn[3] = {}, wn[3] = {};
    float contact[4] = {}, feet[12] = {};
    float dt = 0.f;
    if (valid) {
      const int fi = items.Factor(t);
      float const *const *s = state_pointers + 7 * static_cast<size_t>(t);
      lie::LoadSE3Rows(s[0], X);
      lie::LoadSE3Rows(s[4], Y);
#pragma unroll
      for (int i = 0; i < 3; ++i) {
        v[i] = LoadReadOnly(s[1] + i);
        w[i] = LoadReadOnly(s[2] + i);
        vn[i] = LoadReadOnly(s[5] + i);
        wn[i] = LoadReadOnly(s[6] + i);
      }
#pragma unroll
      for (int i = 0; i < 12; ++i) {
        F[i] = LoadReadOnly(s[3] + i);
        feet[i] = LoadReadOnly(foot_positions + 12 * static_cast<size_t>(fi) + i);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i)
        contact[i] = LoadReadOnly(contacts + 4 * static_cast<size_t>(fi) + i);
      dt = LoadReadOnly(time_steps + fi);
    } else {
      X[0] = X[5] = X[10] = Y[0] = Y[5] = Y[10] = 1.f;
    }
    const float *R = X;  // rows 0..2, pitch 4
    const float p[3] = {X[3], X[7], X[11]};

    // --- Residual ---
    float rho[3];
#pragma unroll
    for (int i = 0; i < 3; ++i) rho[i] = R[i] * v[0] + R[4 + i] * v[1] + R[8 + i] * v[2];
    const float step[6] = {dt * w[0], dt * w[1], dt * w[2], dt * rho[0], dt * rho[1], dt * rho[2]};
    float E[16], e[6];
    lie::SE3StepDefect(X, Y, step, E, e);

    // Total force and world torque about the base: Σ s_i f_i, Σ s_i (p_i - p) × f_i.
    float force[3] = {0.f, 0.f, 0.f}, torque_w[3] = {0.f, 0.f, 0.f}, arm[12];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float *f = F + 3 * k;
#pragma unroll
      for (int i = 0; i < 3; ++i) {
        arm[3 * k + i] = feet[3 * k + i] - p[i];
        force[i] += contact[k] * f[i];
      }
      float c[3];
      Cross(arm + 3 * k, f, c);
#pragma unroll
      for (int i = 0; i < 3; ++i) torque_w[i] += contact[k] * c[i];
    }
    float torque_b[3], force_b[3];  // Rᵀ τ_w, Rᵀ F
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      torque_b[i] = R[i] * torque_w[0] + R[4 + i] * torque_w[1] + R[8 + i] * torque_w[2];
      force_b[i] = R[i] * force[0] + R[4 + i] * force[1] + R[8 + i] * force[2];
    }
    const float inv_m = 1.f / prm.mass;
    const float J[3] = {prm.inertia[0], prm.inertia[1], prm.inertia[2]};
    const float Jw[3] = {J[0] * w[0], J[1] * w[1], J[2] * w[2]};
    float gyro[3];
    Cross(w, Jw, gyro);

    float res[kRows];
#pragma unroll
    for (int i = 0; i < 6; ++i) res[i] = e[i];
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      res[6 + i] = vn[i] - v[i] - dt * (force[i] * inv_m - (i == 2 ? prm.gravity : 0.f));
      res[9 + i] = wn[i] - w[i] - dt * (torque_b[i] - gyro[i]) / J[i];
    }
    WriteWarpRows<kColumns, kRowStride>(stage, lane, res, kRows, count,
                                        residuals + static_cast<size_t>(warp_first) * kRows, kRows);
    if constexpr (!kJacobian) return;

    // --- Jacobian, one row at a time ---
    lie::SE3StepDefectJacobian Jd;
    lie::InitSE3StepDefectJacobian(e, step, E, &Jd);
    float *jac_base = jacobians + static_cast<size_t>(warp_first) * kRows * kColumns;
    float row[kColumns];

    // Pose rows (lie::RigidBodyPoseRow): ∂e/∂T_k, ∂e/∂v, ∂e/∂ω and ∂e/∂T_{k+1};
    // no force dependence.
#pragma unroll
    for (int i = 0; i < 6; ++i) {
      lie::RigidBodyPoseRow<kColumns, 24>(Jd, i, dt, R, rho, row);
      WriteWarpRows<kColumns, kRowStride>(stage, lane, row, kColumns, count,
                                          jac_base + i * kColumns, kRows * kColumns);
    }

    // Velocity rows: ∂/∂v = -I; ∂/∂f_k = -dt s_k / m I; ∂/∂v_{k+1} = I.
#pragma unroll
    for (int i = 0; i < 3; ++i) {
#pragma unroll
      for (int j = 0; j < kColumns; ++j) row[j] = 0.f;
      row[6 + i] = -1.f;
#pragma unroll
      for (int k = 0; k < 4; ++k) row[12 + 3 * k + i] = -dt * contact[k] * inv_m;
      row[30 + i] = 1.f;
      WriteWarpRows<kColumns, kRowStride>(stage, lane, row, kColumns, count,
                                          jac_base + (6 + i) * kColumns, kRows * kColumns);
    }

    // Rate rows (s = dt / J_i): ∂/∂δφ = -s [τ_b]x; ∂/∂δρ = -s [Rᵀ F]x (moving the base
    // moves every lever arm); ∂/∂ω = -I + s ([ω]x J - [Jω]x);
    // ∂/∂f_k = -s s_k Rᵀ [p_k - p]x; ∂/∂ω_{k+1} = I.
    const float W[9] = {0.f, -w[2], w[1], w[2], 0.f, -w[0], -w[1], w[0], 0.f};
    const float V[9] = {0.f, -Jw[2], Jw[1], Jw[2], 0.f, -Jw[0], -Jw[1], Jw[0], 0.f};
    const float Tb[9] = {0.f,          -torque_b[2], torque_b[1], torque_b[2], 0.f,
                         -torque_b[0], -torque_b[1], torque_b[0], 0.f};
    const float Fb[9] = {0.f,         -force_b[2], force_b[1], force_b[2], 0.f,
                         -force_b[0], -force_b[1], force_b[0], 0.f};
#pragma unroll
    for (int i = 0; i < 3; ++i) {
#pragma unroll
      for (int j = 0; j < kColumns; ++j) row[j] = 0.f;
      const float s = dt / J[i];
#pragma unroll
      for (int j = 0; j < 3; ++j) {
        row[j] = -s * Tb[i * 3 + j];
        row[3 + j] = -s * Fb[i * 3 + j];
        row[9 + j] = (i == j ? -1.f : 0.f) + s * (W[i * 3 + j] * J[j] - V[i * 3 + j]);
        row[33 + j] = i == j ? 1.f : 0.f;
      }
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float *a = arm + 3 * k;
        // Row i of Rᵀ [a]x: (Rᵀ[a]x)[i][j] = Σ_m R[m][i] [a]x[m][j].
        const float r0 = R[i], r1 = R[4 + i], r2 = R[8 + i];  // column i of R
        const float m0 = r1 * a[2] - r2 * a[1];               // [a]x columns dotted with R[:, i]
        const float m1 = r2 * a[0] - r0 * a[2];
        const float m2 = r0 * a[1] - r1 * a[0];
        const float g = -s * contact[k];
        row[12 + 3 * k + 0] = g * m0;
        row[12 + 3 * k + 1] = g * m1;
        row[12 + 3 * k + 2] = g * m2;
      }
      WriteWarpRows<kColumns, kRowStride>(stage, lane, row, kColumns, count,
                                          jac_base + (9 + i) * kColumns, kRows * kColumns);
    }
  }
};

}  // namespace factor
}  // namespace cunlsdx
