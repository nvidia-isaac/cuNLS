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

#include "cunls/minimizer/problem/problem.h"

#include <algorithm>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

#include "cunls/common/cuda_stream.h"
#include "cunls/common/helper.h"
#include "cunls/common/log.h"
#include "cunls/factor/constraint_factor_batch.h"
#include "cunls/factor/kinematics/articulation_factor_batch.h"
#include "cunls/minimizer/problem/problem_kernels.h"
#include "cunls/state/articulation_state_batch.h"
#include "cunls/state/vector_state_batch.h"

namespace cunls {

namespace {

size_t NumSlots(const FactorBatch &factor_batch) { return factor_batch.StateSizes().size(); }

}  // namespace

// ---------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------

void Problem::Register(FactorBatch *factor_batch, LossFunctionBatch *loss_function_batch,
                       Connectivity connectivity,
                       std::optional<JacobianMode> jacobian_mode_override) {
  residual_batches_.emplace_back(factor_batch, loss_function_batch);
  connectivity_.push_back(std::move(connectivity));
  jacobian_mode_overrides_.emplace_back(jacobian_mode_override);
  state_pointers_.emplace_back();
}

void Problem::AddFactorBatch(FactorBatch *factor_batch, const std::vector<float *> &state_pointers,
                             std::optional<JacobianMode> jacobian_mode_override) {
  AddFactorBatch(factor_batch, nullptr, state_pointers, jacobian_mode_override);
}

void Problem::AddFactorBatch(FactorBatch *factor_batch, LossFunctionBatch *loss_function_batch,
                             const std::vector<float *> &state_pointers,
                             std::optional<JacobianMode> jacobian_mode_override) {
  Connectivity c;
  c.kind = Connectivity::Kind::kHostList;
  c.host = state_pointers;
  // The device table holds the whole capacity, so a later SetStatePointers
  // after SetNumActiveFactors never reallocates.
  const size_t capacity =
      factor_batch == nullptr ? 0 : factor_batch->Capacity() * NumSlots(*factor_batch);
  c.table.resize(std::max(capacity, state_pointers.size()));
  if (!state_pointers.empty()) {
    c.table.CopyFromHost(state_pointers.data(), state_pointers.size());
  }
  Register(factor_batch, loss_function_batch, std::move(c), jacobian_mode_override);
}

void Problem::AddFactorBatch(FactorBatch *factor_batch, LossFunctionBatch *loss_function_batch,
                             float *const *device_state_pointers,
                             std::optional<JacobianMode> jacobian_mode_override) {
  Connectivity c;
  c.kind = Connectivity::Kind::kDevicePointers;
  c.user_pointers = device_state_pointers;
  Register(factor_batch, loss_function_batch, std::move(c), jacobian_mode_override);
}

void Problem::AddFactorBatch(FactorBatch *factor_batch, LossFunctionBatch *loss_function_batch,
                             const std::vector<StateBatch *> &slot_state_batches,
                             const int *device_state_indices,
                             std::optional<JacobianMode> jacobian_mode_override) {
  Connectivity c;
  c.kind = Connectivity::Kind::kDeviceIndices;
  c.user_indices = device_state_indices;
  c.slot_batches = slot_state_batches;
  if (factor_batch != nullptr) {
    c.table.resize(factor_batch->Capacity() * NumSlots(*factor_batch));
  }
  Register(factor_batch, loss_function_batch, std::move(c), jacobian_mode_override);
}

void Problem::AddFactorBatch(FactorBatch *factor_batch, float *const *device_state_pointers,
                             std::optional<JacobianMode> jacobian_mode_override) {
  AddFactorBatch(factor_batch, nullptr, device_state_pointers, jacobian_mode_override);
}

void Problem::AddFactorBatch(FactorBatch *factor_batch,
                             const std::vector<StateBatch *> &slot_state_batches,
                             const int *device_state_indices,
                             std::optional<JacobianMode> jacobian_mode_override) {
  AddFactorBatch(factor_batch, nullptr, slot_state_batches, device_state_indices,
                 jacobian_mode_override);
}

void Problem::SetStatePointers(size_t residual_batch_index,
                               const std::vector<float *> &state_pointers) {
  if (residual_batch_index >= connectivity_.size()) {
    throw std::out_of_range("Problem::SetStatePointers: residual batch index out of range (got " +
                            std::to_string(residual_batch_index) + ", expected below " +
                            std::to_string(connectivity_.size()) +
                            "). Fix: pass the index AddFactorBatch gave the batch.");
  }
  Connectivity &c = connectivity_[residual_batch_index];
  if (c.kind != Connectivity::Kind::kHostList) {
    throw std::logic_error("Problem::SetStatePointers: residual batch " +
                           std::to_string(residual_batch_index) +
                           " was registered with a device table (got a host pointer list). Fix: "
                           "rewrite that device table instead.");
  }
  c.host = state_pointers;
  c.table.resize(std::max(c.table.size(), state_pointers.size()));
  if (!state_pointers.empty()) {
    c.table.CopyFromHost(state_pointers.data(), state_pointers.size());
  }
}

void Problem::AddStateBatch(StateBatch *state_batch) { state_batches_.push_back(state_batch); }

// ---------------------------------------------------------------------------
// Device tables
// ---------------------------------------------------------------------------

size_t Problem::NumStatePointers(size_t residual_batch_index) const {
  const FactorBatch *f = residual_batches_[residual_batch_index].GetFactorBatch();
  return f->NumActiveFactors() * NumSlots(*f);
}

void Problem::ExpandIndices(size_t residual_batch_index, cudaStream_t stream) const {
  const Connectivity &c = connectivity_[residual_batch_index];
  problem_internal::SlotTable slots;
  slots.num_slots = static_cast<int>(c.slot_batches.size());
  for (size_t b = 0; b < c.slot_batches.size(); ++b) {
    slots.base[b] = c.slot_batches[b]->StateDevicePtr(0);
    slots.ambient[b] = static_cast<int>(c.slot_batches[b]->AmbientSize());
  }
  problem_internal::LaunchExpandIndices(
      stream, c.user_indices, NumStatePointers(residual_batch_index), slots, c.table.data());
}

int Problem::Device() const {
  for (const StateBatch *batch : state_batches_) {
    if (batch->Capacity() == 0) continue;
    cudaPointerAttributes attributes{};
    if (cudaPointerGetAttributes(&attributes, batch->StateDevicePtr(0)) != cudaSuccess) {
      (void)cudaGetLastError();  // not a CUDA pointer: clear the error
      continue;
    }
    if (attributes.type == cudaMemoryTypeDevice || attributes.type == cudaMemoryTypeManaged) {
      return attributes.device;
    }
  }
  return -1;
}

int Problem::CheckDevice(const char *caller, cudaStream_t stream, int *buffers_device) const {
  const int device = Device();
  if (device < 0) return device;
  const auto fail = [&](const char *what, int got, const std::string &fix) {
    std::ostringstream msg;
    msg << caller << ": " << what << " device " << got << " but the problem's states are on device "
        << device << " (got " << got << ", expected " << device << "). Fix: " << fix;
    LogError(msg.str());
    throw std::invalid_argument(msg.str());
  };
  int current = -1;
  THROW_ON_CUDA_ERROR(cudaGetDevice(&current));
  if (current != device) {
    fail("the current device is", current,
         "make device " + std::to_string(device) + " current (cudaSetDevice) before the call.");
  }
#if CUDART_VERSION >= 12080
  // Not while the stream is being captured into a graph: cudaStreamGetDevice there fails the
  // capture with some drivers.
  const bool own_stream =
      stream != nullptr && stream != cudaStreamLegacy && stream != cudaStreamPerThread;
  cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
  if (own_stream) THROW_ON_CUDA_ERROR(cudaStreamIsCapturing(stream, &capture));
  if (own_stream && capture == cudaStreamCaptureStatusNone) {
    int stream_device = -1;
    THROW_ON_CUDA_ERROR(cudaStreamGetDevice(stream, &stream_device));
    if (stream_device != device) {
      fail("the stream is on", stream_device,
           "pass a stream of device " + std::to_string(device) +
               " (Python: wp.get_stream(\"cuda:" + std::to_string(device) + "\")).");
    }
  }
#else
  (void)stream;
#endif
  if (buffers_device != nullptr) {
    if (*buffers_device >= 0 && *buffers_device != device) {
      fail("this solver's buffers are on", *buffers_device, "use one solver per device.");
    }
    *buffers_device = device;
  }
  return device;
}

void Problem::PrepareStatePointers(cudaStream_t stream) const {
  for (size_t i = 0; i < connectivity_.size(); ++i) {
    if (connectivity_[i].kind == Connectivity::Kind::kDeviceIndices) {
      ExpandIndices(i, stream);
    }
  }
}

float *const *Problem::DeviceStatePointers(size_t residual_batch_index) const {
  const Connectivity &c = connectivity_[residual_batch_index];
  return c.kind == Connectivity::Kind::kDevicePointers ? c.user_pointers : c.table.data();
}

const std::vector<float *> &Problem::HostStatePointers(size_t residual_batch_index) const {
  const Connectivity &c = connectivity_[residual_batch_index];
  const size_t n = NumStatePointers(residual_batch_index);
  std::vector<float *> &view = state_pointers_[residual_batch_index];
  if (c.kind == Connectivity::Kind::kHostList) {
    if (c.host.size() == n) {
      return c.host;  // the common case: no copy
    }
    view.assign(c.host.begin(), c.host.begin() + std::min(n, c.host.size()));
    return view;
  }
  // Device tables: order the download after any pending writes to the table on
  // other streams, then expand (index tables) and copy.
  THROW_ON_CUDA_ERROR(cudaDeviceSynchronize());
  if (c.kind == Connectivity::Kind::kDeviceIndices) {
    ExpandIndices(residual_batch_index, nullptr);
  }
  view.resize(n);
  if (n > 0) {
    THROW_ON_CUDA_ERROR(cudaMemcpy(view.data(), DeviceStatePointers(residual_batch_index),
                                   n * sizeof(float *), cudaMemcpyDeviceToHost));
  }
  return view;
}

// ---------------------------------------------------------------------------
// Validation
// ---------------------------------------------------------------------------

/**
 * @brief Host-only check of the inputs and active sizes; returns an error
 * message, or an empty string when everything is consistent.
 *
 * Loops over batches only (never over factors or states), so it is cheap
 * enough to run at the start of every minimization.
 */
std::string Problem::SizeError() const {
  std::ostringstream err;
  for (size_t j = 0; j < state_batches_.size(); ++j) {
    const StateBatch *sb = state_batches_[j];
    if (sb == nullptr) {
      return "State batch " + std::to_string(j) + " is nullptr.";
    }
    if (sb->NumActiveStates() > sb->Capacity()) {
      err << "State batch " << j << ": NumActiveStates() = " << sb->NumActiveStates()
          << " exceeds Capacity() = " << sb->Capacity()
          << ". Fix: construct the batch with a larger capacity or activate fewer states.";
      return err.str();
    }
    if (sb->NumConstStates() > sb->ConstCapacity() ||
        sb->NumConstStates() > sb->NumActiveStates()) {
      err << "State batch " << j << ": " << sb->NumConstStates() << " constant states for "
          << sb->NumActiveStates() << " active states (constant-id "
          << "capacity " << sb->ConstCapacity()
          << "). Fix: the constant count must not exceed the constant-id capacity or the active "
             "count.";
      return err.str();
    }
  }
  size_t active_factors = 0;
  for (size_t i = 0; i < residual_batches_.size(); i++) {
    const FactorBatch *factor_batch = residual_batches_[i].GetFactorBatch();
    if (factor_batch == nullptr) {
      return "Factor batch of residual batch " + std::to_string(i) + " is nullptr.";
    }
    if (factor_batch->NumActiveFactors() > factor_batch->Capacity()) {
      err << "Residual batch " << i << ": NumActiveFactors() = " << factor_batch->NumActiveFactors()
          << " exceeds Capacity() = " << factor_batch->Capacity()
          << "; custom factor batches must pass their capacity to the base constructor "
             "(SizedFactorBatch(capacity)).";
      return err.str();
    }
    if (factor_batch->NumActiveFactors() > 0 && NumSlots(*factor_batch) == 0) {
      // Its residuals would depend on no unknown: constant costs with nothing to solve for.
      err << "Residual batch " << i
          << ": the factors read no states (got 0 state slots, expected at least 1). Fix: give "
             "the factor batch the states its residual depends on, or leave a constant cost out "
             "of the problem.";
      return err.str();
    }
    active_factors += factor_batch->NumActiveFactors();
    const Connectivity &c = connectivity_[i];
    const size_t needed = NumStatePointers(i);
    switch (c.kind) {
      case Connectivity::Kind::kHostList:
        if (c.host.size() < needed) {
          err << "Residual batch " << i << ": " << c.host.size()
              << " state pointers for NumActiveFactors() x StateSizes().size() = " << needed
              << "; pass a list of that size (Problem::SetStatePointers after "
                 "SetNumActiveFactors).";
          return err.str();
        }
        break;
      case Connectivity::Kind::kDevicePointers:
        if (c.user_pointers == nullptr && needed > 0) {
          return "Residual batch " + std::to_string(i) + ": device state-pointer table is nullptr.";
        }
        break;
      case Connectivity::Kind::kDeviceIndices: {
        if (c.user_indices == nullptr && needed > 0) {
          return "Residual batch " + std::to_string(i) + ": device state-index table is nullptr.";
        }
        const auto sizes = factor_batch->StateSizes();
        if (c.slot_batches.size() != sizes.size() ||
            sizes.size() > static_cast<size_t>(problem_internal::kMaxSlots)) {
          err << "Residual batch " << i << ": " << c.slot_batches.size()
              << " slot state batches for " << sizes.size() << " state slots (at most "
              << problem_internal::kMaxSlots << ").";
          return err.str();
        }
        for (size_t b = 0; b < sizes.size(); ++b) {
          StateBatch *sb = c.slot_batches[b];
          if (sb == nullptr ||
              std::find(state_batches_.begin(), state_batches_.end(), sb) == state_batches_.end()) {
            err << "Residual batch " << i << ": slot " << b
                << " names a state batch that is not registered. Fix: add it with "
                   "AddStateBatch first.";
            return err.str();
          }
          if (sb->TangentSize() != sizes[b]) {
            err << "Residual batch " << i << ": slot " << b << " has size " << sizes[b]
                << " but its state batch has tangent " << sb->TangentSize() << ".";
            return err.str();
          }
        }
        break;
      }
    }
  }
  if (!residual_batches_.empty() && active_factors == 0) {
    return "No residual batch has active factors: factor and state batches start with zero "
           "active elements. Fix: call SetNumActiveFactors(n) and SetNumActiveStates(n, "
           "num_const) before solving (Python: set_num_active_factors, set_num_active_states).";
  }
  return "";
}

void Problem::SetProblemPartition(size_t num_problems,
                                  const std::vector<const int *> &state_problem_ids) {
  if (num_problems <= 1) {
    num_problems_ = 0;
    state_problem_ids_.clear();
    return;
  }
  if (state_problem_ids.size() != state_batches_.size()) {
    throw std::invalid_argument(
        "Problem::SetProblemPartition: expected one id array per state "
        "batch (" +
        std::to_string(state_batches_.size()) + "), got " +
        std::to_string(state_problem_ids.size()));
  }
  for (const int *ids : state_problem_ids) {
    if (ids == nullptr) {
      throw std::invalid_argument("Problem::SetProblemPartition: null id array");
    }
  }
  num_problems_ = num_problems;
  state_problem_ids_ = state_problem_ids;
}

void Problem::SetStateStages(const std::vector<const int *> &state_stages) {
  if (state_stages.empty()) {
    state_stages_.clear();
    return;
  }
  if (state_stages.size() != state_batches_.size()) {
    throw std::invalid_argument(
        "Problem::SetStateStages: expected one stage array per state batch (" +
        std::to_string(state_batches_.size()) + "), got " + std::to_string(state_stages.size()));
  }
  for (const int *stages : state_stages) {
    if (stages == nullptr) {
      throw std::invalid_argument("Problem::SetStateStages: null stage array");
    }
  }
  state_stages_ = state_stages;
}

void Problem::SetEliminatedStateBatches(const std::vector<const StateBatch *> &batches) {
  for (size_t i = 0; i < batches.size(); ++i) {
    const StateBatch *batch = batches[i];
    if (batch == nullptr) {
      throw std::invalid_argument("Problem::SetEliminatedStateBatches: null state batch");
    }
    if (std::find(state_batches_.begin(), state_batches_.end(), batch) == state_batches_.end()) {
      throw std::invalid_argument(
          "Problem::SetEliminatedStateBatches: the state batch is not part of this problem");
    }
    if (std::find(batches.begin(), batches.begin() + i, batch) != batches.begin() + i) {
      throw std::invalid_argument(
          "Problem::SetEliminatedStateBatches: a state batch is listed twice");
    }
  }
  eliminated_state_batches_ = batches;
}

void Problem::CheckSizes() const {
  const std::string error = SizeError();
  if (!error.empty()) {
    LogError("{}", error);
    throw std::invalid_argument(error);
  }
  for (size_t i = 0; i < residual_batches_.size(); ++i) {
    if (residual_batches_[i].GetFactorBatch()->NumActiveFactors() == 0) {
      LogWarning("Residual batch {} has no active factors (SetNumActiveFactors not called?).", i);
    }
  }
}

std::string Problem::FindStructureError(cudaStream_t stream) const {
  using problem_internal::StateRange;
  using problem_internal::ValidationError;
  {
    const std::string error = SizeError();
    if (!error.empty()) return error;
  }
  // State batches must not overlap (checked on the host from their ranges).
  std::vector<StateRange> ranges(state_batches_.size());
  int total_blocks = 0;
  for (size_t j = 0; j < state_batches_.size(); ++j) {
    const StateBatch *sb = state_batches_[j];
    const auto *articulation = dynamic_cast<const ArticulationStateBatch *>(sb);
    ranges[j] = {sb->StateDevicePtr(0),
                 static_cast<int>(sb->NumActiveStates()),
                 static_cast<int>(sb->AmbientSize()),
                 static_cast<int>(sb->TangentSize()),
                 total_blocks,
                 articulation != nullptr ? &articulation->Topology() : nullptr};
    total_blocks += ranges[j].num_blocks;
  }
  for (size_t a = 0; a < ranges.size(); ++a) {
    for (size_t b = a + 1; b < ranges.size(); ++b) {
      const float *a0 = ranges[a].base, *a1 = a0 + ranges[a].num_blocks * ranges[a].ambient;
      const float *b0 = ranges[b].base, *b1 = b0 + ranges[b].num_blocks * ranges[b].ambient;
      if (ranges[a].num_blocks > 0 && ranges[b].num_blocks > 0 && a0 < b1 && b0 < a1) {
        return "State batches " + std::to_string(a) + " and " + std::to_string(b) +
               " overlap in memory. Fix: give every state batch its own array.";
      }
    }
  }

  PrepareStatePointers(stream);
  dvector<StateRange> d_ranges(ranges);
  dvector<int> used(static_cast<size_t>(std::max(total_blocks, 1)));
  dvector<ValidationError> error(1);
  THROW_ON_CUDA_ERROR(cudaMemsetAsync(used.data(), 0, used.size() * sizeof(int), stream));
  THROW_ON_CUDA_ERROR(cudaMemsetAsync(error.data(), 0, sizeof(ValidationError), stream));
  for (size_t i = 0; i < residual_batches_.size(); ++i) {
    const FactorBatch *factor = residual_batches_[i].GetFactorBatch();
    const auto sizes = factor->StateSizes();
    problem_internal::SlotTangents slots;
    slots.num_slots = static_cast<int>(std::min<size_t>(sizes.size(), problem_internal::kMaxSlots));
    for (int b = 0; b < slots.num_slots; ++b) slots.tangent[b] = static_cast<int>(sizes[b]);
    // The sizes do not fix an articulation state's layout (its cache follows its topology; two
    // topologies of equal sizes, e.g. mirrored arms, lay it out differently): its factors need
    // a state built on their own topology. A constraint reads its states through the factor it
    // wraps.
    const auto *constraint = dynamic_cast<const ConstraintFactorBatch *>(factor);
    const auto *articulation = dynamic_cast<const ArticulationFactorBatch *>(
        constraint != nullptr ? constraint->Inner() : factor);
    if (articulation != nullptr) slots.layout[0] = &articulation->Topology();
    if (slots.num_slots == 0) {
      continue;
    }
    problem_internal::LaunchCheckPointers(
        stream, DeviceStatePointers(i), NumStatePointers(i), static_cast<int>(i), slots,
        d_ranges.data(), static_cast<int>(ranges.size()), used.data(), error.data());
  }
  for (size_t j = 0; j < state_batches_.size(); ++j) {
    problem_internal::LaunchCheckUsed(stream, used.data(), static_cast<int>(j), ranges[j],
                                      error.data());
    problem_internal::LaunchCheckConstantIds(
        stream, state_batches_[j]->ConstStateIds(), state_batches_[j]->NumConstStates(),
        ranges[j].num_blocks, static_cast<int>(j), error.data());
  }
  ValidationError result;
  THROW_ON_CUDA_ERROR(
      cudaMemcpyAsync(&result, error.data(), sizeof(result), cudaMemcpyDeviceToHost, stream));
  THROW_ON_CUDA_ERROR(cudaStreamSynchronize(stream));
  const std::string batch = std::to_string(result.batch), entry = std::to_string(result.entry);
  switch (result.code) {
    case 0:
      return "";
    case 1:
      return "Residual batch " + batch + ": state pointer " + entry +
             " does not point at an active state of a registered state batch. Fix: add the "
             "state batch to the problem (add_state_batch), raise its NumActiveStates, or "
             "correct the connectivity.";
    case 2:
      return "Residual batch " + batch + ": state pointer " + entry +
             " points into a state batch whose tangent size differs from the state slot's, or "
             "an articulation state built on another topology than the factor's (the factor "
             "expects another state type or robot). Fix: connect the slot to a state of the type "
             "the factor expects (kinematic factors: states built on the factor's "
             "ArticulationTopology object).";
    case 3:
      return "State batch " + batch + ": state " + entry +
             " is not constrained by any factor, so the linear system is singular. Fix: add a "
             "factor on it or lower NumActiveStates (constant states need a factor too).";
    case 4:
      return "State batch " + batch + ": constant id #" + entry +
             " is outside [0, NumActiveStates()). Fix: correct the constant ids or their count.";
    default:
      return "Problem validation failed (code " + std::to_string(result.code) + ").";
  }
}

bool Problem::Validate(cudaStream_t stream) const {
  const std::string error = FindStructureError(stream);
  if (error.empty()) return true;
  LogError("{}", error);
  return false;
}

bool Problem::CheckConsistency() const {
  // Validate checks the sizes on the host first (SizeError), then the graph on the GPU.
  CudaStream stream;
  return Validate(stream.GetStream());
}

// ---------------------------------------------------------------------------
// Accessors
// ---------------------------------------------------------------------------

const std::vector<ResidualBatch> &Problem::GetResidualBatches() const { return residual_batches_; }

const std::vector<StateBatch *> &Problem::GetStateBatches() const { return state_batches_; }

JacobianMode Problem::JacobianModeFor(size_t residual_batch_index,
                                      JacobianMode global_default) const {
  if (residual_batch_index < jacobian_mode_overrides_.size() &&
      jacobian_mode_overrides_[residual_batch_index].has_value()) {
    return *jacobian_mode_overrides_[residual_batch_index];
  }
  return global_default;
}

bool Problem::HasBoxBounds() const {
  for (const StateBatch *batch : state_batches_) {
    if (cunls::HasBoxBounds(batch)) return true;
  }
  return false;
}

}  // namespace cunls
