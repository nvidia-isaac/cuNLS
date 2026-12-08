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
 * @file articulation_view.h
 * @brief What the kinematic factor kernels (cunls/factor/kinematics/kinematics_device.cuh) read
 * of an articulated robot: the kinematic tree (ArticulationView) and the layout of one instance's
 * state. Plain data, usable from host and device code.
 *
 * **Instance state** (the floats a state pointer of a kinematic factor points to), with J joints
 * (== links), C coordinates and T DOFs, `ambient` = C + 12 J + 6 T floats:
 *
 *   - x[0, C): joint_q, the coordinates (ball joints: a quaternion x, y, z, w; free joints: the
 *     position, then a quaternion; other joints: one coordinate per DOF);
 *   - x[C + 12 l, C + 12 l + 12): the world pose of link l as a row-major 3 x 4 [R | p];
 *   - x[C + 12 J + 6 j, ... + 6): the motion column of DOF j, [ω, v]: the world angular velocity
 *     and the world velocity of the point at the world origin, per unit of DOF j.
 *
 * The tangent of an instance has T entries, one per DOF. The link poses and motion columns are a
 * cache that the caller's forward kinematics fills after every state update; the factor
 * primitives only read it (they run no forward kinematics).
 */

#pragma once

namespace cunls {

/**
 * @brief The kinematic tree of an articulation, as device arrays (no ownership): what the
 * kinematic factor kernels need to read an instance state and its cache.
 *
 * Passed by value to the kernels of kinematics_device.cuh; every pointer is device memory shared by
 * all instances. Joints are in topological order of `order` (parents first); joint j moves its
 * child link child[j], so joints and links have the same count J and link l is the child of one
 * joint. The kernels of kinematics_device.cuh read `num_joints`, `num_coords`, `num_dofs`,
 * `ancestor_words`, `type`, `q_start`, `qd_start`, `scalar_coord`, `dof_joint` and `ancestors`; the
 * other fields describe the tree for forward kinematics.
 */
struct ArticulationView {
  int num_joints = 0;      ///< J: joints, equal to the number of links.
  int num_coords = 0;      ///< C: coordinates (joint_q floats) per instance.
  int num_dofs = 0;        ///< T: DOFs, the tangent size of an instance.
  int ambient = 0;         ///< Floats per instance state: C + 12 J + 6 T.
  int ancestor_words = 0;  ///< W = ceil(T / 32): 32-bit words of one link's ancestor-DOF bitset.
  const int *order = nullptr;   ///< J joint indices in topological order, parents first.
  const int *type = nullptr;    ///< J joint type codes (kArticulationBall, kArticulationFree, ...).
  const int *parent = nullptr;  ///< J parent links of the joints (-1: the root frame).
  const int *child = nullptr;   ///< J child links of the joints.
  /** J + 1 coordinate offsets: joint j owns coordinates [q_start[j], q_start[j + 1]). */
  const int *q_start = nullptr;
  /** J + 1 DOF offsets: joint j owns DOFs [qd_start[j], qd_start[j + 1]). */
  const int *qd_start = nullptr;
  const int *dof_dim = nullptr;  ///< 2 J axis counts per joint: (linear, angular).
  const float *X_p = nullptr;    ///< 12 J floats: parent-to-joint transforms, row-major 3 x 4.
  /** 12 J floats: inverse child-to-joint transforms, row-major 3 x 4. */
  const float *X_c_inv = nullptr;
  /** 3 T floats: unit axis of each DOF (zero for ball and free DOFs). */
  const float *axis = nullptr;
  const float *root = nullptr;  ///< 12 floats: the root pose as row-major 3 x 4.
  /** T entries: the coordinate index of each scalar DOF, -1 for DOFs of ball and free joints. */
  const int *scalar_coord = nullptr;
  const int *dof_joint = nullptr;  ///< T entries: the joint that owns each DOF.
  /** J W words: bit j % 32 of word j / 32 of link l is set iff DOF j moves link l. */
  const unsigned *ancestors = nullptr;
};

/** @brief Joint type code of a ball joint (coordinates: a quaternion x, y, z, w; 3 DOFs). */
constexpr int kArticulationBall = 2;
/** @brief Joint type code of a free joint (coordinates: position, then a quaternion; 6 DOFs). */
constexpr int kArticulationFree = 4;

}  // namespace cunls
