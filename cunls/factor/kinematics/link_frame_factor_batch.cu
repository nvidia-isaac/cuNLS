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

// The link-frame wrapper: its two kernels are in cunls/factor/kinematics/kinematics_kernels.cuh;
// the inner factor's evaluation between them stays here.

#include <algorithm>
#include <stdexcept>
#include <string>

#include "cunls/common/helper.h"
#include "cunls/factor/constraint_factor_batch.h"
#include "cunls/factor/kinematics/kinematics_kernels.cuh"
#include "cunls/factor/kinematics/link_frame_factor_batch.h"

namespace cunls {

static_assert(LinkFrameFactorBatch::kMaxInnerSlots == kernels::factor::kLinkFrameMaxSlots,
              "slot limits differ");
static_assert(static_cast<int>(FrameView::kPose) ==
                      static_cast<int>(kernels::factor::FrameView::kPose) &&
                  static_cast<int>(FrameView::kPosition) ==
                      static_cast<int>(kernels::factor::FrameView::kPosition) &&
                  static_cast<int>(FrameView::kOrientation) ==
                      static_cast<int>(kernels::factor::FrameView::kOrientation),
              "FrameView values differ");

namespace {

std::string SlotList(const std::vector<size_t> &sizes) {
  std::string out = "[";
  for (size_t i = 0; i < sizes.size(); ++i) {
    out += (i ? ", " : "") + std::to_string(sizes[i]);
  }
  return out + "]";
}

const char *ViewName(FrameView view) {
  switch (view) {
    case FrameView::kPose:
      return "kPose";
    case FrameView::kPosition:
      return "kPosition";
    case FrameView::kOrientation:
      return "kOrientation";
  }
  return "an unknown view";
}

}  // namespace

LinkFrameFactorBatch::LinkFrameFactorBatch(const ArticulationTopology &topology, FactorBatch *inner,
                                           const std::vector<LinkFrameSlot> &frame_slots,
                                           const int *topology_links, const float *frame_offsets)
    : ArticulationFactorBatch(topology, inner != nullptr ? inner->ResidualsSize() : 0,
                              inner != nullptr ? inner->Capacity() : 0),
      inner_(inner),
      frame_slots_(frame_slots),
      topology_links_(topology_links),
      frame_offsets_(frame_offsets) {
  const std::string cls = "LinkFrameFactorBatch: ";
  if (inner == nullptr) {
    throw std::invalid_argument(cls +
                                "inner is null (expected a factor batch over link frame "
                                "views). Fix: pass the factor to wrap.");
  }
  if (topology_links == nullptr) {
    throw std::invalid_argument(cls +
                                "topology_links is null (expected a device array of "
                                "frame_slots.size() ints per factor). Fix: pass the "
                                "topology link of every frame slot.");
  }
  if (dynamic_cast<const ConstraintFactorBatchBase *>(inner) != nullptr) {
    throw std::invalid_argument(
        cls +
        "inner is a constraint batch (got a ConstraintFactorBatchBase, expected a plain "
        "factor: a wrapped constraint is hidden from AugmentedLagrangianMinimizer). Fix: "
        "wrap the plain factor here, then wrap this batch in ConstraintFactorBatch.");
  }
  const auto sizes = inner->StateSizes();
  if (sizes.size() > static_cast<size_t>(kMaxInnerSlots)) {
    throw std::invalid_argument(cls + "the inner factor has " + std::to_string(sizes.size()) +
                                " state slots (expected at most " + std::to_string(kMaxInnerSlots) +
                                "). Fix: wrap a factor with fewer states.");
  }
  if (frame_slots.empty()) {
    throw std::invalid_argument(cls +
                                "frame_slots is empty (expected at least one state slot of "
                                "the inner factor). Fix: list the inner factor's slots that "
                                "receive a view of a link frame.");
  }
  std::vector<int> seen;
  for (const LinkFrameSlot &slot : frame_slots) {
    const int s = slot.inner_slot;
    const int view = static_cast<int>(slot.view);
    if (view < 0 || view > static_cast<int>(FrameView::kOrientation)) {
      throw std::invalid_argument(cls + "frame slot " + std::to_string(s) + " has view " +
                                  std::to_string(view) +
                                  " (expected kPose, kPosition or kOrientation). Fix: pass a "
                                  "FrameView value.");
    }
    const size_t tangent = static_cast<size_t>(
        kernels::factor::LinkFrameViewTangent(static_cast<kernels::factor::FrameView>(slot.view)));
    if (s < 0 || static_cast<size_t>(s) >= sizes.size() || sizes[s] != tangent) {
      throw std::invalid_argument(
          cls + "frame slot " + std::to_string(s) + " cannot take view " + ViewName(slot.view) +
          " (got inner state sizes " + SlotList(sizes) + ", expected slot " + std::to_string(s) +
          " of size " + std::to_string(tangent) +
          "). Fix: name an inner slot of the view's size: kPose 6 (SE(3)), kPosition 3 (a "
          "3-vector), kOrientation 3 (SO(3)).");
    }
    if (std::find(seen.begin(), seen.end(), s) != seen.end()) {
      throw std::invalid_argument(cls + "frame slot " + std::to_string(s) +
                                  " is listed twice (expected distinct slots). Fix: list each "
                                  "slot once; two frames need two slots in the inner factor.");
    }
    seen.push_back(s);
  }
}

bool LinkFrameFactorBatch::IsFrameSlot(int k) const {
  return std::any_of(frame_slots_.begin(), frame_slots_.end(),
                     [k](const LinkFrameSlot &slot) { return slot.inner_slot == k; });
}

std::vector<size_t> LinkFrameFactorBatch::StateSizes() const {
  std::vector<size_t> out = {static_cast<size_t>(Topology().DofCount())};
  const auto sizes = inner_->StateSizes();
  for (size_t k = 0; k < sizes.size(); ++k) {
    if (!IsFrameSlot(static_cast<int>(k))) {
      out.push_back(sizes[k]);
    }
  }
  return out;
}

bool LinkFrameFactorBatch::Evaluate(float *residuals, float *jacobians,
                                    float const *const *state_pointers, cudaStream_t stream,
                                    const int *factor_ids, size_t num_factor_ids) const {
  const size_t num_factors = NumActiveFactors();
  const size_t n = num_factor_ids == 0 ? num_factors : num_factor_ids;
  if (n == 0 || num_factors == 0) {
    return true;
  }

  kernels::factor::LinkFrameSlotMap map;
  const auto sizes = inner_->StateSizes();
  map.num_inner = static_cast<int>(sizes.size());
  map.num_frame_slots = static_cast<int>(frame_slots_.size());
  for (int s = 0; s < map.num_frame_slots; ++s) {
    map.frame_inner[s] = frame_slots_[s].inner_slot;
    map.frame_view[s] = static_cast<kernels::factor::FrameView>(frame_slots_[s].view);
  }
  map.num_outer = 1;
  map.outer_cols = Topology().DofCount();
  for (int k = 0; k < map.num_inner; ++k) {
    map.inner_col[k] = map.inner_cols;
    map.inner_cols += static_cast<int>(sizes[k]);
    if (IsFrameSlot(k)) {
      map.outer_of_inner[k] = -1;
      continue;
    }
    const int o = map.num_outer++;
    map.outer_of_inner[k] = o;
    map.inner_of_outer[o] = k;
    map.outer_col[o] = map.outer_cols;
    map.outer_cols += static_cast<int>(sizes[k]);
  }

  const size_t m = ResidualsSize();
  frames_.resize(
      std::max(frames_.size(), n * map.num_frame_slots * kernels::factor::kLinkFrameFloats));
  inner_pointers_.resize(std::max(inner_pointers_.size(), n * map.num_inner));
  const cunls::FactorItems items{static_cast<int>(n), static_cast<int>(num_factors),
                                 factor_ids,          state_pointers,
                                 residuals,           jacobians};
  THROW_ON_KERNEL_ERROR(cunls::kernels::factor::GatherLinkFrames(
      DxView(), map, items, topology_links_, frame_offsets_, frames_.data(), inner_pointers_.data(),
      stream));

  float *inner_jac = nullptr;
  if (jacobians != nullptr) {
    inner_jacobians_.resize(std::max(inner_jacobians_.size(), n * m * map.inner_cols));
    inner_jac = inner_jacobians_.data();
  }
  if (!inner_->Evaluate(residuals, inner_jac, inner_pointers_.data(), stream, factor_ids,
                        num_factor_ids)) {
    return false;
  }
  THROW_ON_KERNEL_ERROR(cunls::kernels::factor::CarryLinkFrameJacobians(
      DxView(), map, static_cast<int>(m), items, topology_links_, frames_.data(), inner_jac,
      stream));
  return true;
}

}  // namespace cunls
