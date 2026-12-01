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
 * @file articulation.h
 * @brief What the kinematic factor primitives read of an articulated robot: the kinematic tree
 * (ArticulationView) and the layout of one instance's state. Plain data, usable from host code,
 * device code and NVRTC.
 *
 * **Instance state** (the floats a state pointer of a kinematic factor points to), with J joints
 * (== links), C coordinates and T DOFs:
 *
 *   - x[0, C): joint_q, the coordinates;
 *   - x[C + 12 l, C + 12 l + 12): the world pose of link l as a row-major 3 x 4 [R | p];
 *   - x[C + 12 J + 6 j, ... + 6): the motion column of DOF j, [ω, v]: the world angular velocity
 *     and the world velocity of the point at the world origin, per unit of DOF j.
 *
 * The link poses and motion columns are a cache that forward kinematics fills; the factor
 * primitives only read it.
 */

#pragma once

namespace cunlsdx {

/**
 * @brief The kinematic tree, as device arrays (no ownership). Joints are in topological order
 * of `order` (parents first); joint j moves its child link child[j].
 */
struct ArticulationView {
  int num_joints = 0;              ///< J (== number of links).
  int num_coords = 0;              ///< C: coordinates per instance.
  int num_dofs = 0;                ///< T: tangent size of an instance.
  int ambient = 0;                 ///< Floats per instance: C + 12 J + 6 T.
  int ancestor_words = 0;          ///< W = ceil(T / 32): words of one link's ancestor-DOF bitset.
  const int *order = nullptr;      ///< J joint indices, parents first.
  const int *type = nullptr;       ///< J joint types (kArticulationBall, kArticulationFree, ...).
  const int *parent = nullptr;     ///< J parent links (-1: root frame).
  const int *child = nullptr;      ///< J child links.
  const int *q_start = nullptr;    ///< J + 1 coordinate offsets.
  const int *qd_start = nullptr;   ///< J + 1 DOF offsets.
  const int *dof_dim = nullptr;    ///< 2 J (linear, angular) axis counts.
  const float *X_p = nullptr;      ///< 12 J: parent-to-joint transforms as row-major 3 x 4.
  const float *X_c_inv = nullptr;  ///< 12 J: inverse child-to-joint transforms, row-major 3 x 4.
  const float *axis = nullptr;     ///< 3 T: unit axis of each DOF (0 for ball / free DOFs).
  const float *root = nullptr;     ///< 12: the root pose as row-major 3 x 4.
  /** T entries: the coordinate of each scalar DOF, -1 for ball and free DOFs. */
  const int *scalar_coord = nullptr;
  const int *dof_joint = nullptr;  ///< T: the joint that owns each DOF.
  /** J W words: bit j of link l is set iff DOF j moves link l. */
  const unsigned *ancestors = nullptr;
};

/** @brief Joint type code of a ball joint (coordinates: a quaternion x, y, z, w; 3 DOFs). */
constexpr int kArticulationBall = 2;
/** @brief Joint type code of a free joint (coordinates: p, then a quaternion; 6 DOFs). */
constexpr int kArticulationFree = 4;

/**
 * @brief How a link frame is handed to a wrapped factor's state slot (see
 * cunls/factor/kinematics/kinematics_kernels.cuh, GatherLinkFrames).
 */
enum class FrameView : int {
  kPose = 0,         ///< Row-major 4 x 4 world_from_frame (16 floats); tangent 6, [ω, v] body.
  kPosition = 1,     ///< The frame origin in the world (3 floats); tangent 3, additive.
  kOrientation = 2,  ///< Row-major 3 x 3 world_from_frame rotation (9 floats); tangent 3, body.
};

/** @brief State slots a link-frame wrapper's inner factor may have. */
constexpr int kLinkFrameMaxSlots = 8;

/**
 * @brief Scratch floats per item and frame slot of a link-frame wrapper: room for the largest
 * view (kPose, 16), in the layout of the view's state type.
 */
constexpr int kLinkFrameFloats = 16;

/**
 * @brief How a link-frame wrapper's slots map to its inner factor's (passed by value to kernels).
 *
 * The wrapper's state 0 is an articulation instance (tangent T); its other states are the inner
 * factor's slots that are not frame slots, in order. Frame slot s is inner slot frame_inner[s]
 * with view frame_view[s]; inner slot k is outer slot outer_of_inner[k] (-1: a frame slot) and
 * outer slot o >= 1 is inner slot inner_of_outer[o]; inner slot k's Jacobian columns start at
 * inner_col[k], outer slot o's (o >= 1) at outer_col[o].
 */
struct LinkFrameSlotMap {
  int num_inner = 0;        ///< State slots of the inner factor.
  int num_outer = 0;        ///< State slots of the wrapper (1 + the passed-through slots).
  int num_frame_slots = 0;  ///< Inner slots that receive a link frame.
  int inner_cols = 0;       ///< Jacobian columns of the inner factor.
  int outer_cols = 0;       ///< Jacobian columns of the wrapper (T + passed-through tangents).
  int frame_inner[kLinkFrameMaxSlots] = {};       ///< Inner slot of each frame slot.
  FrameView frame_view[kLinkFrameMaxSlots] = {};  ///< View of each frame slot.
  int outer_of_inner[kLinkFrameMaxSlots] = {};    ///< Outer slot of each inner slot, or -1.
  int inner_col[kLinkFrameMaxSlots] = {};         ///< First Jacobian column of each inner slot.
  int inner_of_outer[kLinkFrameMaxSlots] = {};    ///< Inner slot of each outer slot >= 1.
  int outer_col[kLinkFrameMaxSlots] = {};         ///< First Jacobian column of each outer slot.
};

}  // namespace cunlsdx
