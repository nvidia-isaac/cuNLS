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
 * @file kinematics.cuh
 * @brief Kinematic factors on articulated robots (link targets, posture, mimic
 * joints) and the two steps of the link-frame wrapper, which feeds link frames to any factor.
 * Each reads instances of an articulation (state layout and ArticulationView:
 * cunlsdx/factor/articulation.h) and only their cache of link poses and motion columns: no forward
 * kinematics. State 0 of every item is an instance, with tangent T = v.num_dofs; Jacobians have
 * T columns for it (FactorItems layout). Device code only: compiles with NVRTC.
 *
 * Unlike the per-item device functions of other families, these are thread-scope kernel
 * templates: inlined into a wrapper kernel, their bodies compile to different code (measured up
 * to 5% slower for posture and link orientation), so the kernels themselves are the device part.
 * Each kernel takes the items' fields (FactorItems layout, restrict-qualified) as parameters;
 * cunls/factor/kinematics/kinematics_kernels.cuh launches them, a JIT system can compile and launch
 * them itself.
 */

#pragma once

#include "cunlsdx/core/items.h"
#include "cunlsdx/core/memory.cuh"
#include "cunlsdx/factor/articulation.h"
#include "cunlsdx/lie/lie.cuh"

namespace cunlsdx {
namespace factor {

/** @brief Which rows a link-target factor has. */
enum class LinkTargetRows {
  kPosition,     ///< 3 rows: a point on the link against a world position.
  kOrientation,  ///< 3 rows: the link (times an offset) against a world orientation.
  kPose,         ///< 6 rows: position, then orientation.
};

/** The quiet NaN of an invalid link or DOF (the bits of the C library's NAN, 0x7fc00000). */
__device__ __forceinline__ float KinematicNaN() { return __int_as_float(0x7fc00000); }

/**
 * @brief Threads per block of the link-target, posture and mimic-joint kernels, which map thread
 * blockIdx.x * kKinematicsBlock + threadIdx.x to its item (and lane); the block size of every
 * kinematics launch.
 */
constexpr int kKinematicsBlock = 128;

/** @brief Lanes per item of MimicJointKernel. */
constexpr int kMimicJointGroup = 8;

/**
 * Link targets (blocks of kKinematicsBlock threads): one group of G lanes (a power of 2 up to
 * 32) per item t, groups past the end do nothing. Every
 * lane computes the residual (a few dozen flops), lane 0 writes it, and lane l writes Jacobian
 * columns l, l + G, ... of every row, so each row is written with consecutive stores.
 *
 * Rows: kPosition r = R_L c + p_L - target (3 floats per target), kOrientation
 * r = Log(R_L R_off R_targetᵀ) (targets: quaternions x, y, z, w), kPose both, position first
 * (7 floats per target: position, quaternion); each row times its weight. `links` holds a link
 * per factor; `frames` the per-factor point (kPosition, 3 floats), rotation offset
 * (kOrientation, quaternion, 4) or frame offset (kPose, 7); null: none. `weights`: m per factor,
 * or null. The Jacobian is m x T (FactorItems layout); a link outside the topology gives a NaN
 * residual and a zero Jacobian.
 */
template <LinkTargetRows kRows, int G, bool kJacobian>
__global__ void __launch_bounds__(kKinematicsBlock)
    LinkTargetKernel(ArticulationView v, const int *__restrict__ links,
                     const float *__restrict__ frames, const float *__restrict__ targets,
                     const float *__restrict__ weights, float const *const *__restrict__ state_ptrs,
                     float *__restrict__ residuals, float *__restrict__ jacobians, int num_items,
                     const int *__restrict__ factor_ids, int num_factors) {
  const FactorItems items{num_items, num_factors, factor_ids, state_ptrs, residuals, jacobians};
  constexpr int m = kRows == LinkTargetRows::kPose ? 6 : 3;
  constexpr int kPos = kRows == LinkTargetRows::kOrientation ? -1 : 0;  // first position row
  constexpr int kOri =
      kRows == LinkTargetRows::kPosition ? -1 : (kRows == LinkTargetRows::kPose ? 3 : 0);
  const int t =
      static_cast<int>((blockIdx.x * static_cast<size_t>(kKinematicsBlock) + threadIdx.x) / G);
  const int lane = threadIdx.x % G;
  if (t >= items.num_items) return;
  const int f = items.Factor(t);
  const float *x = items.state_pointers[t];
  const int link = LoadReadOnly(links + f);
  if (link < 0 || link >= v.num_joints) {
    // Not a link of the topology: NaN residual (diagnose reports it), zero Jacobian, and no read
    // past the instance's cache.
    if (lane == 0) {
#pragma unroll
      for (int i = 0; i < m; ++i) items.residuals[static_cast<size_t>(t) * m + i] = KinematicNaN();
    }
    if constexpr (kJacobian) {
      float *J = items.jacobians + static_cast<size_t>(t) * m * v.num_dofs;
      for (int j = lane; j < m * v.num_dofs; j += G) J[j] = 0.f;
    }
    return;
  }
  const float *P = x + v.num_coords + 12 * link;
  const float RL[9] = {P[0], P[1], P[2], P[4], P[5], P[6], P[8], P[9], P[10]};

  float w[m];
#pragma unroll
  for (int r = 0; r < m; ++r) w[r] = weights != nullptr ? LoadReadOnly(weights + m * f + r) : 1.f;

  float r[m];
  float xw[3] = {0.f, 0.f, 0.f};  // world point (position rows)
  float Jinv[9];                  // J_l⁻¹ of the rotation residual (orientation rows)
  if constexpr (kPos >= 0) {
    float c[3] = {0.f, 0.f, 0.f};
    if (frames != nullptr) {
      const int stride = kRows == LinkTargetRows::kPose ? 7 : 3;
#pragma unroll
      for (int i = 0; i < 3; ++i) c[i] = LoadReadOnly(frames + stride * f + i);
    }
    const int tstride = kRows == LinkTargetRows::kPose ? 7 : 3;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      xw[i] = RL[3 * i] * c[0] + RL[3 * i + 1] * c[1] + RL[3 * i + 2] * c[2] + P[4 * i + 3];
      r[kPos + i] = xw[i] - LoadReadOnly(targets + tstride * f + i);
    }
  }
  if constexpr (kOri >= 0) {
    float Rcur[9];
    if (frames != nullptr) {
      const int stride = kRows == LinkTargetRows::kPose ? 7 : 4;
      const int at = kRows == LinkTargetRows::kPose ? 3 : 0;
      float q[4], Roff[9];
#pragma unroll
      for (int i = 0; i < 4; ++i) q[i] = LoadReadOnly(frames + stride * f + at + i);
      lie::QuatToMatrix<true>(q, Roff);
      lie::MatMul3x3(RL, Roff, Rcur);
    } else {
#pragma unroll
      for (int i = 0; i < 9; ++i) Rcur[i] = RL[i];
    }
    const int tstride = kRows == LinkTargetRows::kPose ? 7 : 4;
    const int tat = kRows == LinkTargetRows::kPose ? 3 : 0;
    float q[4], Rt[9];
#pragma unroll
    for (int i = 0; i < 4; ++i) q[i] = LoadReadOnly(targets + tstride * f + tat + i);
    lie::QuatToMatrix<true>(q, Rt);
    float M[9];  // Rcur Rtᵀ
#pragma unroll
    for (int a = 0; a < 3; ++a) {
#pragma unroll
      for (int b = 0; b < 3; ++b) {
        M[3 * a + b] = Rcur[3 * a] * Rt[3 * b] + Rcur[3 * a + 1] * Rt[3 * b + 1] +
                       Rcur[3 * a + 2] * Rt[3 * b + 2];
      }
    }
    float phi[3];
    lie::LogSO3(M, 3, phi);
    if constexpr (kJacobian) lie::SO3JacobianLeftInverse(phi, Jinv, 3);
#pragma unroll
    for (int i = 0; i < 3; ++i) r[kOri + i] = phi[i];
  }

  if (lane == 0) {
#pragma unroll
    for (int i = 0; i < m; ++i) items.residuals[static_cast<size_t>(t) * m + i] = w[i] * r[i];
  }
  if constexpr (kJacobian) {
    const int T = v.num_dofs;
    const unsigned *anc = v.ancestors + static_cast<size_t>(link) * v.ancestor_words;
    const float *columns = x + v.num_coords + 12 * v.num_joints;
    float *J = items.jacobians + static_cast<size_t>(t) * m * T;
    for (int j = lane; j < T; j += G) {
      float col[m];
      if ((LoadReadOnly(anc + (j >> 5)) >> (j & 31)) & 1u) {
        const float *c = columns + 6 * j;
        const float om[3] = {c[0], c[1], c[2]};
        if constexpr (kPos >= 0) {
          col[kPos + 0] = om[1] * xw[2] - om[2] * xw[1] + c[3];
          col[kPos + 1] = om[2] * xw[0] - om[0] * xw[2] + c[4];
          col[kPos + 2] = om[0] * xw[1] - om[1] * xw[0] + c[5];
        }
        if constexpr (kOri >= 0) {
#pragma unroll
          for (int i = 0; i < 3; ++i) {
            col[kOri + i] = Jinv[3 * i] * om[0] + Jinv[3 * i + 1] * om[1] + Jinv[3 * i + 2] * om[2];
          }
        }
      } else {
#pragma unroll
        for (int i = 0; i < m; ++i) col[i] = 0.f;
      }
#pragma unroll
      for (int i = 0; i < m; ++i) J[static_cast<size_t>(i) * T + j] = w[i] * col[i];
    }
  }
}

/** phi = Log(R(q) R(q*)ᵀ) for quaternions q, q* (x, y, z, w). */
__device__ __forceinline__ void PostureQuatError(const float *q, const float *qt, float *phi) {
  float R[9], Rt[9], M[9];
  lie::QuatToMatrix<true>(q, R);
  lie::QuatToMatrix<true>(qt, Rt);
#pragma unroll
  for (int a = 0; a < 3; ++a) {
#pragma unroll
    for (int b = 0; b < 3; ++b) {
      M[3 * a + b] =
          R[3 * a] * Rt[3 * b] + R[3 * a + 1] * Rt[3 * b + 1] + R[3 * a + 2] * Rt[3 * b + 2];
    }
  }
  lie::LogSO3(M, 3, phi);
}

/**
 * Posture (blocks of kKinematicsBlock threads): one group of G lanes per item t, groups past
 * the end do nothing. r = joint_q - target per joint in
 * the tangent (ball and free rotations: Log(R(q) R(q*)ᵀ)), times the per-DOF weight; T rows.
 * Lane 0 writes the residual; lane l writes Jacobian columns l, l + G, ...: a column's only
 * nonzero entries are in the rows of the same joint (block diagonal: J_l⁻¹ for rotation
 * blocks, identity otherwise). `targets`: C floats (a joint_q) per factor; `weights`: T per
 * factor, or null.
 */
template <int G, bool kJacobian>
__global__ void __launch_bounds__(kKinematicsBlock)
    PostureKernel(ArticulationView v, const float *__restrict__ targets,
                  const float *__restrict__ weights, float const *const *__restrict__ state_ptrs,
                  float *__restrict__ residuals, float *__restrict__ jacobians, int num_items,
                  const int *__restrict__ factor_ids, int num_factors) {
  const FactorItems items{num_items, num_factors, factor_ids, state_ptrs, residuals, jacobians};
  const int t =
      static_cast<int>((blockIdx.x * static_cast<size_t>(kKinematicsBlock) + threadIdx.x) / G);
  const int lane = threadIdx.x % G;
  if (t >= items.num_items) return;
  const int f = items.Factor(t);
  const int T = v.num_dofs, C = v.num_coords;
  const float *x = items.state_pointers[t];
  const float *qt = targets + static_cast<size_t>(f) * C;
  const float *w = weights != nullptr ? weights + static_cast<size_t>(f) * T : nullptr;

  if (lane == 0) {
    float *res = items.residuals + static_cast<size_t>(t) * T;
    for (int j = 0; j < v.num_joints; ++j) {
      const int q0 = v.q_start[j], d0 = v.qd_start[j], n = v.qd_start[j + 1] - d0;
      const int type = v.type[j];
      float r[6];
      if (type == kArticulationBall) {
        PostureQuatError(x + q0, qt + q0, r);
      } else if (type == kArticulationFree) {
        for (int i = 0; i < 3; ++i) r[i] = x[q0 + i] - LoadReadOnly(qt + q0 + i);
        PostureQuatError(x + q0 + 3, qt + q0 + 3, r + 3);
      } else {
        for (int i = 0; i < n; ++i) r[i] = x[q0 + i] - LoadReadOnly(qt + q0 + i);
      }
      for (int i = 0; i < n; ++i)
        res[d0 + i] = (w != nullptr ? LoadReadOnly(w + d0 + i) : 1.f) * r[i];
    }
  }
  if constexpr (kJacobian) {
    float *Jt = items.jacobians + static_cast<size_t>(t) * T * T;
    for (int c = lane; c < T; c += G) {
      const int j = v.dof_joint[c];
      const int q0 = v.q_start[j], d0 = v.qd_start[j], d1 = v.qd_start[j + 1];
      const int type = v.type[j];
      // Rows of joint j: 3x3 J_l⁻¹ for rotation blocks, identity otherwise.
      float Jinv[9];
      int rot0 = -1;  // first row/column of the rotation block, if any
      if (type == kArticulationBall || type == kArticulationFree) {
        rot0 = type == kArticulationBall ? d0 : d0 + 3;
        float phi[3];
        PostureQuatError(x + (type == kArticulationBall ? q0 : q0 + 3),
                         qt + (type == kArticulationBall ? q0 : q0 + 3), phi);
        lie::SO3JacobianLeftInverse(phi, Jinv, 3);
      }
      for (int r = 0; r < T; ++r) {
        float value = 0.f;
        if (r >= d0 && r < d1) {
          if (rot0 >= 0 && r >= rot0 && r < rot0 + 3 && c >= rot0 && c < rot0 + 3) {
            value = Jinv[3 * (r - rot0) + (c - rot0)];
          } else if (r == c) {
            value = 1.f;
          }
          if (w != nullptr) value *= LoadReadOnly(w + r);
        }
        Jt[static_cast<size_t>(r) * T + c] = value;
      }
    }
  }
}

/**
 * Mimic joints (blocks of kKinematicsBlock threads): one group of kMimicJointGroup lanes per
 * item t, groups past the end do nothing. One row,
 * r = q_m - (a + b q_r) for the scalar coordinates of DOFs mimic_dofs[f] and reference_dofs[f]
 * (coefficients: a, b per factor); lane l writes Jacobian columns l, l + kMimicJointGroup, ....
 * A DOF outside the topology, or of a ball or free joint, gives a NaN residual and a zero row.
 */
template <bool kJacobian>
__global__ void __launch_bounds__(kKinematicsBlock)
    MimicJointKernel(ArticulationView v, const int *__restrict__ mimic_dofs,
                     const int *__restrict__ reference_dofs, const float *__restrict__ coefficients,
                     float const *const *__restrict__ state_ptrs, float *__restrict__ residuals,
                     float *__restrict__ jacobians, int num_items,
                     const int *__restrict__ factor_ids, int num_factors) {
  const FactorItems items{num_items, num_factors, factor_ids, state_ptrs, residuals, jacobians};
  const int t = static_cast<int>(
      (blockIdx.x * static_cast<size_t>(kKinematicsBlock) + threadIdx.x) / kMimicJointGroup);
  const int lane = threadIdx.x % kMimicJointGroup;
  if (t >= items.num_items) return;
  const int f = items.Factor(t);
  const int dm = LoadReadOnly(mimic_dofs + f), dr = LoadReadOnly(reference_dofs + f);
  const float a = LoadReadOnly(coefficients + 2 * f), b = LoadReadOnly(coefficients + 2 * f + 1);
  // A DOF outside the topology, or of a BALL / FREE joint, has no scalar coordinate: NaN residual.
  const bool in_range = dm >= 0 && dm < v.num_dofs && dr >= 0 && dr < v.num_dofs;
  const int cm = in_range ? v.scalar_coord[dm] : -1, cr = in_range ? v.scalar_coord[dr] : -1;
  const float *x = items.state_pointers[t];
  if (lane == 0) {
    items.residuals[t] = (cm < 0 || cr < 0) ? KinematicNaN() : x[cm] - (a + b * x[cr]);
  }
  if constexpr (kJacobian) {
    float *J = items.jacobians + static_cast<size_t>(t) * v.num_dofs;
    // A DOF without a scalar coordinate (out of range, BALL or FREE): NaN residual, zero row.
    const bool valid = cm >= 0 && cr >= 0;
    for (int c = lane; c < v.num_dofs; c += kMimicJointGroup) {
      J[c] = valid ? (c == dm ? 1.f : 0.f) - (c == dr ? b : 0.f) : 0.f;
    }
  }
}

/** Tangent size of a link-frame view (kPose 6, kPosition and kOrientation 3). */
__host__ __device__ constexpr int LinkFrameViewTangent(FrameView view) {
  return view == FrameView::kPose ? 6 : 3;
}

/**
 * Link-frame wrapper, gather step: one thread per item t (thread blockIdx.x * blockDim.x +
 * threadIdx.x; threads past the end do nothing). For each frame slot s, the view of
 * F_s = X_L X_off = (R, p) into `frames` (kLinkFrameFloats per item and slot, at
 * (t * num_frame_slots + s), in the layout of the view's state type; link -1 is the world; NaN
 * for a link outside the topology),
 * and the inner factor's state pointers `inner_ptrs` (num_inner per item; frame slots: the view
 * in `frames`; others: this item's pointers). `topology_links`: num_frame_slots links per
 * factor; `frame_offsets`: 7 floats (p, then a quaternion x, y, z, w) per factor and slot, or
 * null for none. `state_ptrs` has map.num_outer pointers per item.
 */
template <int kUnused = 0>
__global__ void GatherLinkFramesKernel(ArticulationView v, LinkFrameSlotMap map,
                                       const int *__restrict__ topology_links,
                                       const float *__restrict__ frame_offsets,
                                       float const *const *__restrict__ state_ptrs,
                                       float *__restrict__ frames, float **__restrict__ inner_ptrs,
                                       int num_items, const int *__restrict__ factor_ids,
                                       int num_factors) {
  const FactorItems items{num_items, num_factors, factor_ids, state_ptrs, nullptr, nullptr};
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= items.num_items) return;
  const int f = items.Factor(t);
  const float *x = items.state_pointers[static_cast<size_t>(t) * map.num_outer];
  const int nF = map.num_frame_slots;
  for (int s = 0; s < nF; ++s) {
    const int link = LoadReadOnly(topology_links + static_cast<size_t>(f) * nF + s);
    float *F = frames + (static_cast<size_t>(t) * nF + s) * kLinkFrameFloats;
    float R[9], p[3];
    if (link < -1 || link >= v.num_joints) {
      for (int i = 0; i < 9; ++i) R[i] = KinematicNaN();
      p[0] = p[1] = p[2] = KinematicNaN();
    } else {
      // Link -1 is the world: its pose is the identity, so the frame is X_off itself.
      constexpr float kWorld[12] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
      const float *P = link >= 0 ? x + v.num_coords + 12 * link : kWorld;  // [R | p] 3x4
      float Ro[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1}, po[3] = {0, 0, 0};
      if (frame_offsets != nullptr) {
        const float *o = frame_offsets + (static_cast<size_t>(f) * nF + s) * 7;
        po[0] = LoadReadOnly(o);
        po[1] = LoadReadOnly(o + 1);
        po[2] = LoadReadOnly(o + 2);
        float qx = LoadReadOnly(o + 3), qy = LoadReadOnly(o + 4), qz = LoadReadOnly(o + 5),
              qw = LoadReadOnly(o + 6);
        const float n = rsqrtf(qx * qx + qy * qy + qz * qz + qw * qw);
        qx *= n, qy *= n, qz *= n, qw *= n;
        Ro[0] = 1.f - 2.f * (qy * qy + qz * qz);
        Ro[1] = 2.f * (qx * qy - qz * qw);
        Ro[2] = 2.f * (qx * qz + qy * qw);
        Ro[3] = 2.f * (qx * qy + qz * qw);
        Ro[4] = 1.f - 2.f * (qx * qx + qz * qz);
        Ro[5] = 2.f * (qy * qz - qx * qw);
        Ro[6] = 2.f * (qx * qz - qy * qw);
        Ro[7] = 2.f * (qy * qz + qx * qw);
        Ro[8] = 1.f - 2.f * (qx * qx + qy * qy);
      }
#pragma unroll
      for (int a = 0; a < 3; ++a) {
#pragma unroll
        for (int b = 0; b < 3; ++b) {
          R[3 * a + b] = P[4 * a] * Ro[b] + P[4 * a + 1] * Ro[3 + b] + P[4 * a + 2] * Ro[6 + b];
        }
        p[a] = P[4 * a] * po[0] + P[4 * a + 1] * po[1] + P[4 * a + 2] * po[2] + P[4 * a + 3];
      }
    }
    switch (map.frame_view[s]) {
      case FrameView::kPose:  // row-major 4x4
#pragma unroll
        for (int a = 0; a < 3; ++a) {
          F[4 * a] = R[3 * a];
          F[4 * a + 1] = R[3 * a + 1];
          F[4 * a + 2] = R[3 * a + 2];
          F[4 * a + 3] = p[a];
        }
        F[12] = F[13] = F[14] = 0.f;
        F[15] = 1.f;
        break;
      case FrameView::kPosition:
#pragma unroll
        for (int i = 0; i < 3; ++i) F[i] = p[i];
        break;
      case FrameView::kOrientation:  // row-major 3x3
#pragma unroll
        for (int i = 0; i < 9; ++i) F[i] = R[i];
        break;
    }
    inner_ptrs[static_cast<size_t>(t) * map.num_inner + map.frame_inner[s]] = F;
  }
  for (int k = 0; k < map.num_inner; ++k) {
    const int o = map.outer_of_inner[k];
    if (o >= 0) {
      inner_ptrs[static_cast<size_t>(t) * map.num_inner + k] =
          const_cast<float *>(items.state_pointers[static_cast<size_t>(t) * map.num_outer + o]);
    }
  }
}

/**
 * Link-frame wrapper, carry step: one thread per item t and output column c (thread
 * blockIdx.x * blockDim.x + threadIdx.x = t * map.outer_cols + c; threads past the end do
 * nothing; threads of one item write consecutive columns). Column
 * c < T is DOF c, the sum over frame slots of the inner columns of the slot times the motion of
 * its view per unit of DOF c; a later column copies the inner column of its passed-through
 * slot. An item with a link outside the topology gets zero columns. Reads the inner factor's
 * m x map.inner_cols Jacobians `inner_jac` and the views in `frames` (GatherLinkFramesKernel);
 * writes `jac` (m x map.outer_cols per item).
 */
template <int kUnused = 0>
__global__ void CarryLinkFrameJacobianKernel(ArticulationView v, LinkFrameSlotMap map, int m,
                                             const int *__restrict__ topology_links,
                                             float const *const *__restrict__ state_ptrs,
                                             const float *__restrict__ frames,
                                             const float *__restrict__ inner_jac,
                                             float *__restrict__ jac, int num_items,
                                             const int *__restrict__ factor_ids, int num_factors) {
  const FactorItems items{num_items, num_factors, factor_ids, state_ptrs, nullptr, jac};
  const size_t gid = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  const int Jo = map.outer_cols, Ji = map.inner_cols, T = v.num_dofs;
  const int t = static_cast<int>(gid / Jo), c = static_cast<int>(gid % Jo);
  if (t >= items.num_items) return;
  const float *Jin = inner_jac + static_cast<size_t>(t) * m * Ji;
  float *Jout = items.jacobians + static_cast<size_t>(t) * m * Jo;
  const int f = items.Factor(t);
  const int nF = map.num_frame_slots;
  for (int s = 0; s < nF; ++s) {
    const int link = LoadReadOnly(topology_links + static_cast<size_t>(f) * nF + s);
    if (link < -1 || link >= v.num_joints) {
      // A link outside the topology: the residual is NaN, so the whole Jacobian row block is
      // zero, the inner factor's columns for the other slots included.
      for (int r = 0; r < m; ++r) Jout[static_cast<size_t>(r) * Jo + c] = 0.f;
      return;
    }
  }
  if (c >= T) {  // a passed-through slot
    int o = 1;
    while (o + 1 < map.num_outer && c >= map.outer_col[o + 1]) ++o;
    const int ci = map.inner_col[map.inner_of_outer[o]] + (c - map.outer_col[o]);
    for (int r = 0; r < m; ++r)
      Jout[static_cast<size_t>(r) * Jo + c] = Jin[static_cast<size_t>(r) * Ji + ci];
    return;
  }
  const float *x = items.state_pointers[static_cast<size_t>(t) * map.num_outer];
  const float *col = x + v.num_coords + 12 * v.num_joints + 6 * c;
  const float om[3] = {col[0], col[1], col[2]}, vl[3] = {col[3], col[4], col[5]};
  float b[kLinkFrameMaxSlots][6];
  bool moves[kLinkFrameMaxSlots];
  for (int s = 0; s < nF; ++s) {
    const int link = LoadReadOnly(topology_links + static_cast<size_t>(f) * nF + s);
    moves[s] =
        link >= 0 && link < v.num_joints &&
        ((LoadReadOnly(v.ancestors + static_cast<size_t>(link) * v.ancestor_words + (c >> 5)) >>
          (c & 31)) &
         1u);
    if (!moves[s]) continue;
    const float *F = frames + (static_cast<size_t>(t) * nF + s) * kLinkFrameFloats;
    const FrameView view = map.frame_view[s];
    // Row stride of R within the view (4x4 pose: 4; 3x3 orientation: 3).
    const int rs = view == FrameView::kPose ? 4 : 3;
    if (view != FrameView::kOrientation) {
      // u = ω × p + v: the world velocity of the frame origin per unit of DOF c.
      const float p[3] = {view == FrameView::kPose ? F[3] : F[0],
                          view == FrameView::kPose ? F[7] : F[1],
                          view == FrameView::kPose ? F[11] : F[2]};
      const float u[3] = {om[1] * p[2] - om[2] * p[1] + vl[0], om[2] * p[0] - om[0] * p[2] + vl[1],
                          om[0] * p[1] - om[1] * p[0] + vl[2]};
      if (view == FrameView::kPosition) {
#pragma unroll
        for (int i = 0; i < 3; ++i) b[s][i] = u[i];
        continue;
      }
#pragma unroll
      for (int i = 0; i < 3; ++i) {  // Rᵀu: column i of R is (F[i], F[rs + i], F[2 rs + i])
        b[s][3 + i] = F[i] * u[0] + F[rs + i] * u[1] + F[2 * rs + i] * u[2];
      }
    }
#pragma unroll
    for (int i = 0; i < 3; ++i) b[s][i] = F[i] * om[0] + F[rs + i] * om[1] + F[2 * rs + i] * om[2];
  }
  for (int r = 0; r < m; ++r) {
    const float *row = Jin + static_cast<size_t>(r) * Ji;
    float acc = 0.f;
    for (int s = 0; s < nF; ++s) {
      if (!moves[s]) continue;
      const float *g = row + map.inner_col[map.frame_inner[s]];
      const int k_end = LinkFrameViewTangent(map.frame_view[s]);
      for (int k = 0; k < k_end; ++k) acc += g[k] * b[s][k];
    }
    Jout[static_cast<size_t>(r) * Jo + c] = acc;
  }
}

}  // namespace factor
}  // namespace cunlsdx
