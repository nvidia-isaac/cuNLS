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
 * @file registration.cuh
 * @brief Point-cloud registration factors of an SE(3) state T = [R t; 0 1]
 * (row-major 4 x 4) per item and 3D points (and normals) per factor, 3 floats each:
 *   - point-to-point: r = p - T q (3 rows);
 *   - point-to-plane: r = n_q · (p - T q) (1 row);
 *   - symmetric point-to-plane: r = (T p - T⁻¹ q) · (n_p + n_q) (1 row).
 * Jacobians are 1 x 6 or 3 x 6 per item, right perturbation T Exp([ω, ρ]). One thread per item;
 * outputs in the FactorItems layout (cunlsdx/core/items.h), each skipped when null.
 * Device code only: compiles with NVRTC.
 */

#pragma once

#include "cunlsdx/core/items.h"

namespace cunlsdx {
namespace factor {

/**
 * Point-to-point, item tid: r = p - (R q + t), J = [R [q]x | -R].
 *
 * =============================================================================
 * MATHEMATICAL MODEL
 * =============================================================================
 *
 * Residual:
 *     r = p - T @ q = p - (R * q + t)
 *
 * where:
 *   - p is the target 3D point (observation)
 *   - q is the source 3D point (observation)
 *   - T = [R, t; 0, 1] is the SE(3) transformation (state)
 *   - R is the 3x3 rotation matrix
 *   - t = [tx, ty, tz] is the translation vector
 *
 * =============================================================================
 * JACOBIAN DERIVATION
 * =============================================================================
 *
 * Using right perturbation: T' = T * Exp(delta), delta = [omega; rho]
 * where omega (3D) is the rotation component and rho (3D) is the translation.
 *
 * For small delta:
 *     T' @ q = R(I + [omega]_x)q + R*rho + t
 *            = (Rq + t) + R([omega]_x * q + rho)
 *
 * Therefore:
 *     r(delta) = p - T'@q = r(0) - R([omega]_x * q + rho)
 *
 * Jacobian (3x6):
 *     d(r)/d(omega) = R * [q]_x    (columns 0-2, rotation part)
 *     d(r)/d(rho)   = -R           (columns 3-5, translation part)
 *
 * where [q]_x is the skew-symmetric matrix of q:
 *     [q]_x = [  0   -q_z   q_y ]
 *             [ q_z    0   -q_x ]
 *             [-q_y   q_x    0  ]
 *
 * =============================================================================
 * MEMORY LAYOUT
 * =============================================================================
 *
 * Input: States Array
 *     state_pointers[i] -> SE(3) pose for correspondence i (16 floats,
 * row-major)
 *
 * SE(3) storage (row-major 4x4):
 *     [ R00  R01  R02  tx  ]     indices: [0]  [1]  [2]  [3]
 *     [ R10  R11  R12  ty  ]              [4]  [5]  [6]  [7]
 *     [ R20  R21  R22  tz  ]              [8]  [9]  [10] [11]
 *     [  0    0    0    1  ]              [12] [13] [14] [15]
 *
 * Output: Residuals (3 floats per correspondence)
 *     residuals[3*i + 0] = r_x
 *     residuals[3*i + 1] = r_y
 *     residuals[3*i + 2] = r_z
 *
 * Output: Jacobians (3x6 = 18 floats per correspondence, row-major)
 *     | omega_x  omega_y  omega_z  rho_x  rho_y  rho_z |
 *     +------------------------------------------------+
 *     | J00      J01      J02      J03    J04    J05   |  row 0 (r_x)
 *     | J10      J11      J12      J13    J14    J15   |  row 1 (r_y)
 *     | J20      J21      J22      J23    J24    J25   |  row 2 (r_z)
 *     +------------------------------------------------+
 *
 *     Columns 0-2: d(r)/d(omega) = R * [q]_x
 *     Columns 3-5: d(r)/d(rho)   = -R
 */
__device__ __forceinline__ void PointToPointItem(const FactorItems &items, int tid,
                                                 const float *p_observations,
                                                 const float *q_observations) {
  const int m = items.Factor(tid);
  float const *const *state_pointers = items.state_pointers;
  float *residuals = items.residuals;
  float *jacobians = items.jacobians;

  constexpr int kDim = 3;
  constexpr int kTangentDim = 6;

  // Read the SE3 transform from the state
  auto param_ptr = state_pointers[tid];

  // Read observation points
  const float *p = p_observations + m * kDim;
  const float *q = q_observations + m * kDim;

  // Extract rotation matrix R and translation t from the SE3 transform
  // The SE(3) state is row-major 4x4: [R(3x3) | t(3x1); 0 | 1]
  float R[3][3];
  float t[3];

#pragma unroll
  for (int i = 0; i < 3; i++) {
    t[i] = param_ptr[i * 4 + 3];
#pragma unroll
    for (int j = 0; j < 3; j++) {
      R[i][j] = param_ptr[i * 4 + j];
    }
  }

  if (residuals != nullptr) {
    // Compute r = p - (R * q + t)
#pragma unroll
    for (int i = 0; i < kDim; i++) {
      float Tq_i = t[i];
#pragma unroll
      for (int j = 0; j < kDim; j++) {
        Tq_i += R[i][j] * q[j];
      }
      residuals[kDim * tid + i] = p[i] - Tq_i;
    }
  }

  if (jacobians != nullptr) {
    // Jacobian is 3x6 (residual dim x tangent dim), stored row-major
    // J = [R * [q]_x | -R]
    //
    // Columns 0-2: d(r)/d(omega) = R * [q]_x
    // Columns 3-5: d(r)/d(rho)   = -R
    //
    // [q]_x = [  0   -q[2]  q[1] ]
    //         [ q[2]   0   -q[0] ]
    //         [-q[1]  q[0]   0   ]

    float *jac_ptr = jacobians + tid * kDim * kTangentDim;

    // Compute R * [q]_x for columns 0-2.
    // Row i of R * [q]_x:
    //   col 0: R[i][1]*q[2] - R[i][2]*q[1]
    //   col 1: R[i][2]*q[0] - R[i][0]*q[2]
    //   col 2: R[i][0]*q[1] - R[i][1]*q[0]
#pragma unroll
    for (int i = 0; i < kDim; i++) {
      // Rotation Jacobian: R * [q]_x
      jac_ptr[i * kTangentDim + 0] = R[i][1] * q[2] - R[i][2] * q[1];
      jac_ptr[i * kTangentDim + 1] = R[i][2] * q[0] - R[i][0] * q[2];
      jac_ptr[i * kTangentDim + 2] = R[i][0] * q[1] - R[i][1] * q[0];

      // Translation Jacobian: -R
      jac_ptr[i * kTangentDim + 3] = -R[i][0];
      jac_ptr[i * kTangentDim + 4] = -R[i][1];
      jac_ptr[i * kTangentDim + 5] = -R[i][2];
    }
  }
}

/**
 * Point-to-plane, item tid: r = n_q · (p - (R q + t)), J = [n'ᵀ [q]x | -n'ᵀ], n' = Rᵀ n_q.
 *
 * =============================================================================
 * MATHEMATICAL MODEL
 * =============================================================================
 *
 * Residual (scalar):
 *     r = Nq^T * (p - T @ q) = Nq . (p - (R * q + t))
 *
 * where:
 *   - p is the target 3D point (observation)
 *   - q is the source 3D point (observation)
 *   - Nq is the plane normal at the target point p, in the target frame (observation; T does
 *     not rotate it)
 *   - T = [R, t; 0, 1] is the SE(3) transformation (state)
 *   - R is the 3x3 rotation matrix
 *   - t = [tx, ty, tz] is the translation vector
 *
 * =============================================================================
 * JACOBIAN DERIVATION
 * =============================================================================
 *
 * Using right perturbation: T' = T * Exp(delta), delta = [omega; rho]
 * where omega (3D) is the rotation component and rho (3D) is the translation.
 *
 * From the point-to-point derivation:
 *     d(p - T@q)/d(delta) = [R * [q]_x | -R]   (3x6 matrix)
 *
 * Since r = Nq^T * (p - T@q), by the chain rule:
 *     d(r)/d(delta) = Nq^T * d(p - T@q)/d(delta)
 *                   = Nq^T * [R * [q]_x | -R]   (1x6 row vector)
 *
 * Let n' = R^T * Nq (the normal rotated into the body frame), then:
 *     Nq^T * R = n'^T
 *
 * Jacobian (1x6):
 *     d(r)/d(omega) = n'^T * [q]_x   (columns 0-2, rotation part)
 *     d(r)/d(rho)   = -n'^T          (columns 3-5, translation part)
 *
 * Expanded:
 *     d(r)/d(omega) = [n'[1]*q[2] - n'[2]*q[1],
 *                      n'[2]*q[0] - n'[0]*q[2],
 *                      n'[0]*q[1] - n'[1]*q[0]]
 *     d(r)/d(rho)   = [-n'[0], -n'[1], -n'[2]]
 *
 * where [q]_x is the skew-symmetric matrix of q:
 *     [q]_x = [  0   -q_z   q_y ]
 *             [ q_z    0   -q_x ]
 *             [-q_y   q_x    0  ]
 *
 * =============================================================================
 * MEMORY LAYOUT
 * =============================================================================
 *
 * Input: States Array
 *     state_pointers[i] -> SE(3) pose for correspondence i (16 floats,
 * row-major)
 *
 * SE(3) storage (row-major 4x4):
 *     [ R00  R01  R02  tx  ]     indices: [0]  [1]  [2]  [3]
 *     [ R10  R11  R12  ty  ]              [4]  [5]  [6]  [7]
 *     [ R20  R21  R22  tz  ]              [8]  [9]  [10] [11]
 *     [  0    0    0    1  ]              [12] [13] [14] [15]
 *
 * Output: Residuals (1 float per correspondence)
 *     residuals[i] = Nq[i] . (p[i] - T @ q[i])
 *
 * Output: Jacobians (1x6 = 6 floats per correspondence, row-major)
 *     | omega_x  omega_y  omega_z  rho_x  rho_y  rho_z |
 *     +------------------------------------------------+
 *     | J0       J1       J2       J3     J4     J5    |
 *     +------------------------------------------------+
 *
 *     Columns 0-2: d(r)/d(omega) = n'^T * [q]_x
 *     Columns 3-5: d(r)/d(rho)   = -n'^T
 *     where n' = R^T * Nq
 */
__device__ __forceinline__ void PointToPlaneItem(const FactorItems &items, int tid,
                                                 const float *p_observations,
                                                 const float *q_observations,
                                                 const float *nq_observations) {
  const int m = items.Factor(tid);
  float const *const *state_pointers = items.state_pointers;
  float *residuals = items.residuals;
  float *jacobians = items.jacobians;

  constexpr int kDim = 3;
  constexpr int kTangentDim = 6;

  // Read the SE3 transform from the state
  auto param_ptr = state_pointers[tid];

  // Read observation points and normal
  const float *p = p_observations + m * kDim;
  const float *q = q_observations + m * kDim;
  const float *nq = nq_observations + m * kDim;

  // Extract rotation matrix R and translation t from the SE3 transform
  // The SE(3) state is row-major 4x4: [R(3x3) | t(3x1); 0 | 1]
  float R[3][3];
  float t[3];

#pragma unroll
  for (int i = 0; i < 3; i++) {
    t[i] = param_ptr[i * 4 + 3];
#pragma unroll
    for (int j = 0; j < 3; j++) {
      R[i][j] = param_ptr[i * 4 + j];
    }
  }

  if (residuals != nullptr) {
    // Compute r = Nq . (p - (R * q + t))
    float r = 0.0f;
#pragma unroll
    for (int i = 0; i < kDim; i++) {
      float diff_i = p[i] - t[i];
#pragma unroll
      for (int j = 0; j < kDim; j++) {
        diff_i -= R[i][j] * q[j];
      }
      r += nq[i] * diff_i;
    }
    residuals[tid] = r;
  }

  if (jacobians != nullptr) {
    // Jacobian is 1x6 (residual dim x tangent dim), stored row-major
    // J = Nq^T * [R * [q]_x | -R] = [n'^T * [q]_x | -n'^T]
    // where n' = R^T * Nq (normal rotated into body frame)

    // Compute n' = R^T * Nq
    // n'[j] = sum_i R[i][j] * Nq[i]
    float np[3];
#pragma unroll
    for (int j = 0; j < kDim; j++) {
      np[j] = 0.0f;
#pragma unroll
      for (int i = 0; i < kDim; i++) {
        np[j] += R[i][j] * nq[i];
      }
    }

    float *jac_ptr = jacobians + tid * kTangentDim;

    // Rotation Jacobian: n'^T * [q]_x
    //   col 0: np[1]*q[2] - np[2]*q[1]
    //   col 1: np[2]*q[0] - np[0]*q[2]
    //   col 2: np[0]*q[1] - np[1]*q[0]
    jac_ptr[0] = np[1] * q[2] - np[2] * q[1];
    jac_ptr[1] = np[2] * q[0] - np[0] * q[2];
    jac_ptr[2] = np[0] * q[1] - np[1] * q[0];

    // Translation Jacobian: -n'^T
    jac_ptr[3] = -np[0];
    jac_ptr[4] = -np[1];
    jac_ptr[5] = -np[2];
  }
}

/**
 * Symmetric point-to-plane, item tid: r = (T p - T⁻¹ q) · N, N = n_p + n_q,
 * J = [-n_Rᵀ [p]x - Nᵀ [v]x | n_Rᵀ + Nᵀ], n_R = Rᵀ N, v = Rᵀ (q - t).
 *
 * =============================================================================
 * MATHEMATICAL MODEL
 * =============================================================================
 *
 * Residual (scalar):
 *     r = (T @ p - T^{-1} @ q) . (Nq + Np)
 *       = ((R*p + t) - R^T*(q - t))^T * N
 *
 * where:
 *   - p is the target 3D point (observation)
 *   - q is the source 3D point (observation)
 *   - Np is the normal vector at p in the target frame (observation)
 *   - Nq is the normal vector at q in the source frame (observation)
 *   - N = Np + Nq is the combined normal
 *   - T = [R, t; 0, 1] is the SE(3) transformation (state)
 *   - R is the 3x3 rotation matrix
 *   - t = [tx, ty, tz] is the translation vector
 *
 * The two terms expand as:
 *   - T @ p   = R*p + t
 *   - T^{-1} @ q = R^T*(q - t) = R^T*q - R^T*t
 *
 * =============================================================================
 * JACOBIAN DERIVATION
 * =============================================================================
 *
 * Using right perturbation: T' = T * Exp(delta), delta = [omega; rho]
 * where omega (3D) is the rotation component and rho (3D) is the translation.
 *
 * Let f = T@p - T^{-1}@q, so r = N^T * f.
 *
 * Perturbation of T@p:
 *     T'@p = R(I + [omega]_x)*p + R*rho + t
 *          = (R*p + t) + R*([omega]_x * p + rho)
 *     d(T@p)/d(omega) = -R * [p]_x
 *     d(T@p)/d(rho)   = R
 *
 * Perturbation of T^{-1}@q (using T'^{-1} = Exp(-delta) * T^{-1}):
 *     T'^{-1}@q = v - omega x v - rho   where v = R^T*(q - t)
 *     d(T^{-1}@q)/d(omega) = [v]_x
 *     d(T^{-1}@q)/d(rho)   = -I
 *
 * Therefore:
 *     df/d(omega) = -R*[p]_x - [v]_x
 *     df/d(rho)   = R + I
 *
 * Jacobian (1x6):
 *     dr/d(omega) = N^T * (-R*[p]_x - [v]_x)
 *                 = -n_R^T * [p]_x - N^T * [v]_x
 *     dr/d(rho)   = N^T * (R + I) = n_R^T + N^T
 *
 * where n_R = R^T * N (combined normal rotated into body frame).
 *
 * Expanded rotation Jacobian:
 *     dr/d(omega)[0] = -(n_R[1]*p[2] - n_R[2]*p[1]) - (N[1]*v[2] - N[2]*v[1])
 *     dr/d(omega)[1] = -(n_R[2]*p[0] - n_R[0]*p[2]) - (N[2]*v[0] - N[0]*v[2])
 *     dr/d(omega)[2] = -(n_R[0]*p[1] - n_R[1]*p[0]) - (N[0]*v[1] - N[1]*v[0])
 *
 * Expanded translation Jacobian:
 *     dr/d(rho)[j] = n_R[j] + N[j]
 *
 * =============================================================================
 * MEMORY LAYOUT
 * =============================================================================
 *
 * Input: States Array
 *     state_pointers[i] -> SE(3) pose for correspondence i (16 floats,
 * row-major)
 *
 * SE(3) storage (row-major 4x4):
 *     [ R00  R01  R02  tx  ]     indices: [0]  [1]  [2]  [3]
 *     [ R10  R11  R12  ty  ]              [4]  [5]  [6]  [7]
 *     [ R20  R21  R22  tz  ]              [8]  [9]  [10] [11]
 *     [  0    0    0    1  ]              [12] [13] [14] [15]
 *
 * Output: Residuals (1 float per correspondence)
 *     residuals[i] = (T@p[i] - T^{-1}@q[i]) . (Nq[i] + Np[i])
 *
 * Output: Jacobians (1x6 = 6 floats per correspondence, row-major)
 *     | omega_x  omega_y  omega_z  rho_x  rho_y  rho_z |
 *     +------------------------------------------------+
 *     | J0       J1       J2       J3     J4     J5    |
 *     +------------------------------------------------+
 *
 *     Columns 0-2: dr/d(omega) = -n_R^T * [p]_x - N^T * [v]_x
 *     Columns 3-5: dr/d(rho)   = n_R^T + N^T
 *     where n_R = R^T * N, v = R^T * (q - t), N = Np + Nq
 */
__device__ __forceinline__ void SymmetricPointToPlaneItem(const FactorItems &items, int tid,
                                                          const float *p_observations,
                                                          const float *q_observations,
                                                          const float *np_observations,
                                                          const float *nq_observations) {
  const int m = items.Factor(tid);
  float const *const *state_pointers = items.state_pointers;
  float *residuals = items.residuals;
  float *jacobians = items.jacobians;

  constexpr int kDim = 3;
  constexpr int kTangentDim = 6;

  // Read the SE3 transform from the state
  auto param_ptr = state_pointers[tid];

  // Read observation points and normals
  const float *p = p_observations + m * kDim;
  const float *q = q_observations + m * kDim;
  const float *np_obs = np_observations + m * kDim;
  const float *nq = nq_observations + m * kDim;

  // Extract rotation matrix R and translation t from the SE3 transform
  // The SE(3) state is row-major 4x4: [R(3x3) | t(3x1); 0 | 1]
  float R[3][3];
  float t[3];

#pragma unroll
  for (int i = 0; i < 3; i++) {
    t[i] = param_ptr[i * 4 + 3];
#pragma unroll
    for (int j = 0; j < 3; j++) {
      R[i][j] = param_ptr[i * 4 + j];
    }
  }

  // Combined normal N = Np + Nq
  float N[3];
#pragma unroll
  for (int i = 0; i < kDim; i++) {
    N[i] = np_obs[i] + nq[i];
  }

  // Compute T @ p = R*p + t
  float Tp[3];
#pragma unroll
  for (int i = 0; i < kDim; i++) {
    Tp[i] = t[i];
#pragma unroll
    for (int j = 0; j < kDim; j++) {
      Tp[i] += R[i][j] * p[j];
    }
  }

  // Compute v = R^T * (q - t) = T^{-1} @ q
  float v[3];
#pragma unroll
  for (int j = 0; j < kDim; j++) {
    v[j] = 0.0f;
#pragma unroll
    for (int i = 0; i < kDim; i++) {
      v[j] += R[i][j] * (q[i] - t[i]);
    }
  }

  if (residuals != nullptr) {
    // Compute r = (T@p - T^{-1}@q) . N where T^{-1}@q = v = R^T*(q - t)
    float r = 0.0f;
#pragma unroll
    for (int i = 0; i < kDim; i++) {
      r += N[i] * (Tp[i] - v[i]);
    }
    residuals[tid] = r;
  }

  if (jacobians != nullptr) {
    // Compute n_R = R^T * N (combined normal rotated into body frame)
    float n_R[3];
#pragma unroll
    for (int j = 0; j < kDim; j++) {
      n_R[j] = 0.0f;
#pragma unroll
      for (int i = 0; i < kDim; i++) {
        n_R[j] += R[i][j] * N[i];
      }
    }

    float *jac_ptr = jacobians + tid * kTangentDim;

    // Rotation Jacobian: dr/d(omega) = -n_R^T * [p]_x - N^T * [v]_x
    //
    // n_R^T * [p]_x:
    //   col 0: n_R[1]*p[2] - n_R[2]*p[1]
    //   col 1: n_R[2]*p[0] - n_R[0]*p[2]
    //   col 2: n_R[0]*p[1] - n_R[1]*p[0]
    //
    // N^T * [v]_x:
    //   col 0: N[1]*v[2] - N[2]*v[1]
    //   col 1: N[2]*v[0] - N[0]*v[2]
    //   col 2: N[0]*v[1] - N[1]*v[0]
    jac_ptr[0] = -(n_R[1] * p[2] - n_R[2] * p[1]) - (N[1] * v[2] - N[2] * v[1]);
    jac_ptr[1] = -(n_R[2] * p[0] - n_R[0] * p[2]) - (N[2] * v[0] - N[0] * v[2]);
    jac_ptr[2] = -(n_R[0] * p[1] - n_R[1] * p[0]) - (N[0] * v[1] - N[1] * v[0]);

    // Translation Jacobian: dr/d(rho) = n_R^T + N^T
    jac_ptr[3] = n_R[0] + N[0];
    jac_ptr[4] = n_R[1] + N[1];
    jac_ptr[5] = n_R[2] + N[2];
  }
}

}  // namespace factor
}  // namespace cunlsdx
