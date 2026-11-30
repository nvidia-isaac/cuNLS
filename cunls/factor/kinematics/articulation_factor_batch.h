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

#pragma once

#include <cstddef>
#include <vector>

#include "cunls/factor/factor_batch.h"
#include "cunls/state/articulation_topology.h"
#include "cunlsdx/factor/articulation.h"

namespace cunls {

/**
 * @brief Base of the kinematic factors: every factor of the batch reads one
 * instance of an ArticulationStateBatch built on `Topology()` as its state 0
 * (state size = the topology's DOF count) and only its cache (link poses,
 * motion columns), never running kinematics itself. Holds what all kinematic factors share:
 * the topology and the residual size.
 *
 * The Jacobian of a factor is ResidualsSize() x DofCount(), row-major; only
 * the columns of DOFs that move the links the factor reads are nonzero.
 */
class ArticulationFactorBatch : public FactorBatch {
 public:
  /** @brief The kinematic tree of the state the factors read. */
  const ArticulationTopology &Topology() const { return topology_; }

  /** @brief Residual rows per factor. */
  size_t ResidualsSize() const final { return residual_size_; }

  /**
   * @brief State 0 is an articulation instance (tangent = the topology's DOF
   * count); the built-in kinematic factors read no other state.
   * LinkFrameFactorBatch appends the other states of the factor it wraps.
   */
  std::vector<size_t> StateSizes() const override {
    return {static_cast<size_t>(topology_.DofCount())};
  }

 protected:
  /**
   * @param topology Kinematic tree; must outlive the batch.
   * @param residual_size Rows per factor.
   * @param capacity Factors the batch's buffers hold (active count starts at 0).
   */
  ArticulationFactorBatch(const ArticulationTopology &topology, size_t residual_size,
                          size_t capacity)
      : FactorBatch(capacity), topology_(topology), residual_size_(residual_size) {}

  /**
   * @brief The topology as cuNLSDx's ArticulationView (cunlsdx/factor/articulation.h), which the
   * kinematic kernels read: the same object as Topology().View() (same layout).
   */
  const cunlsdx::ArticulationView &DxView() const {
    return reinterpret_cast<const cunlsdx::ArticulationView &>(topology_.View());
  }

 private:
  const ArticulationTopology &topology_;
  size_t residual_size_;
};

// DxView reads the topology's view in place: the same layout.
#define CUNLS_SAME_VIEW_FIELD(field)                                 \
  static_assert(offsetof(ArticulationTopology::DeviceView, field) == \
                    offsetof(cunlsdx::ArticulationView, field),      \
                "ArticulationTopology::DeviceView and cunlsdx::ArticulationView differ: " #field)
static_assert(sizeof(ArticulationTopology::DeviceView) == sizeof(cunlsdx::ArticulationView),
              "ArticulationTopology::DeviceView and cunlsdx::ArticulationView differ in size");
CUNLS_SAME_VIEW_FIELD(num_joints);
CUNLS_SAME_VIEW_FIELD(num_coords);
CUNLS_SAME_VIEW_FIELD(num_dofs);
CUNLS_SAME_VIEW_FIELD(ambient);
CUNLS_SAME_VIEW_FIELD(ancestor_words);
CUNLS_SAME_VIEW_FIELD(order);
CUNLS_SAME_VIEW_FIELD(type);
CUNLS_SAME_VIEW_FIELD(parent);
CUNLS_SAME_VIEW_FIELD(child);
CUNLS_SAME_VIEW_FIELD(q_start);
CUNLS_SAME_VIEW_FIELD(qd_start);
CUNLS_SAME_VIEW_FIELD(dof_dim);
CUNLS_SAME_VIEW_FIELD(X_p);
CUNLS_SAME_VIEW_FIELD(X_c_inv);
CUNLS_SAME_VIEW_FIELD(axis);
CUNLS_SAME_VIEW_FIELD(root);
CUNLS_SAME_VIEW_FIELD(scalar_coord);
CUNLS_SAME_VIEW_FIELD(dof_joint);
CUNLS_SAME_VIEW_FIELD(ancestors);
#undef CUNLS_SAME_VIEW_FIELD
static_assert(static_cast<int>(ArticulationJointType::kBall) == cunlsdx::kArticulationBall,
              "joint type codes differ");
static_assert(static_cast<int>(ArticulationJointType::kFree) == cunlsdx::kArticulationFree,
              "joint type codes differ");

}  // namespace cunls
