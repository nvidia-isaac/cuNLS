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

#include <algorithm>
#include <cassert>
#include <climits>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "cunls/common/helper.h"
#include "cunls/minimizer/residual_batch.h"
#include "cunls/robustifier/robust_loss_kernels.cuh"

namespace cunls {

namespace {

/** The squared norms and rho triplets in the workspace (ResidualBatchWorkspaceSizeBytes). */
void MapRobustWorkspace(float *workspace, size_t num_residuals, float **sq_err_out,
                        float3 **rho_out) {
  *sq_err_out = workspace;
  const size_t rho_byte_offset =
      ResidualBatchWorkspaceSizeBytes(num_residuals) - num_residuals * sizeof(float3);
  *rho_out = reinterpret_cast<float3 *>(reinterpret_cast<uint8_t *>(workspace) + rho_byte_offset);
}

}  // namespace

// ============================================================================
// ResidualBatch implementation
// ============================================================================

ResidualBatch::ResidualBatch(FactorBatch *factor_batch, LossFunctionBatch *loss_function)
    : factor_batch_(factor_batch), loss_function_(loss_function) {}

bool ResidualBatch::Evaluate(cudaStream_t stream, float *workspace, float *residuals,
                             float const *const *state_pointers, float *cost, float *jacobians,
                             const int *factor_ids, size_t num_factor_ids) const {
  const size_t items = num_factor_ids == 0 ? factor_batch_->NumActiveFactors() : num_factor_ids;

  // Return before the preconditions below: an empty batch has nothing to
  // evaluate, its buffers are legitimately null (a zero-size DeviceVector has
  // no allocation), and the factor kernels would be launched with a zero-size
  // grid.
  if (items == 0 || factor_batch_->NumActiveFactors() == 0) {
    return true;
  }
  // The factor kernels count items in int: a larger evaluation (RANSAC: factors x hypotheses)
  // must not narrow into a negative count that launches nothing and reports success.
  if (items > static_cast<size_t>(INT_MAX)) {
    throw std::invalid_argument("ResidualBatch::Evaluate: item count exceeds INT_MAX (got " +
                                std::to_string(items) + ", expected <= " + std::to_string(INT_MAX) +
                                "). Fix: evaluate fewer factors or hypotheses per call.");
  }

  assert(residuals != nullptr);
  assert(state_pointers != nullptr);
  assert(workspace != nullptr);

  if (!factor_batch_->Evaluate(residuals, jacobians, state_pointers, stream, factor_ids, items)) {
    return false;
  }
  return ApplyLossToItems(stream, workspace, residuals, cost, jacobians, items);
}

bool ResidualBatch::ApplyLoss(cudaStream_t stream, float *workspace, float *residuals, float *cost,
                              float *jacobians) const {
  return ApplyLossToItems(stream, workspace, residuals, cost, jacobians,
                          factor_batch_->NumActiveFactors());
}

bool ResidualBatch::ApplyLossToItems(cudaStream_t stream, float *workspace, float *residuals,
                                     float *cost, float *jacobians, size_t num_items) const {
  int num_residuals = static_cast<int>(num_items);
  int residual_dim = static_cast<int>(factor_batch_->ResidualsSize());

  if (num_residuals == 0) {
    return true;
  }

  assert(residuals != nullptr);
  assert(workspace != nullptr);

  if (loss_function_ == nullptr) {
    // Trivial loss: nothing to scale, only the cost (if asked for).
    if (cost != nullptr) {
      THROW_ON_KERNEL_ERROR(
          cunls::kernels::loss::TrivialCost(residuals, cost, num_residuals, residual_dim, stream));
    }
    return true;
  }

  float *sq_err_ptr = nullptr;
  float3 *rho_ptr = nullptr;
  MapRobustWorkspace(workspace, num_residuals, &sq_err_ptr, &rho_ptr);
  const auto *rho = reinterpret_cast<const cunlsdx::loss::LossValue *>(rho_ptr);

  // Robust loss path (cuNLSDx's sequence): squared norms, the loss, the Triggs-corrected
  // Jacobians (from the raw residuals), then the scaled residuals and the cost.
  THROW_ON_KERNEL_ERROR(cunls::kernels::loss::SquaredNorms(residuals, sq_err_ptr, num_residuals,
                                                           residual_dim, stream));

  loss_function_->Evaluate(sq_err_ptr, rho_ptr, num_residuals, stream);

  if (jacobians != nullptr) {
    int num_cols = 0;
    for (const auto &d : factor_batch_->StateSizes()) {
      num_cols += d;
    }
    THROW_ON_KERNEL_ERROR(cunls::kernels::loss::WeightJacobians(
        residuals, jacobians, sq_err_ptr, rho, num_residuals, residual_dim, num_cols, stream));
  }

  THROW_ON_KERNEL_ERROR(cunls::kernels::loss::WeightResiduals(residuals, sq_err_ptr, rho,
                                                              num_residuals, residual_dim, stream));

  if (cost != nullptr) {
    THROW_ON_KERNEL_ERROR(cunls::kernels::loss::RobustCost(rho, cost, num_residuals, stream));
  }

  return true;
}

size_t EvaluateFactorCosts(cudaStream_t stream, const std::vector<ResidualBatch> &residual_batches,
                           const std::function<float const *const *(size_t)> &state_pointers,
                           dvector<float> &buffer) {
  size_t num_costs = 0, max_residuals = 0, max_workspace = 0;
  for (size_t i = 0; i < residual_batches.size(); ++i) {
    if (state_pointers(i) == nullptr) {
      continue;
    }
    const FactorBatch *factor_batch = residual_batches[i].GetFactorBatch();
    const size_t n = factor_batch->NumActiveFactors();
    num_costs += n;
    max_residuals = std::max(max_residuals, n * factor_batch->ResidualsSize());
    max_workspace = std::max(max_workspace, ResidualBatchWorkspaceNumFloats(n));
  }
  if (buffer.size() < num_costs + max_residuals + max_workspace) {
    buffer.resize(num_costs + max_residuals + max_workspace);
  }
  float *cost = buffer.data();
  float *residuals = cost + num_costs;
  float *workspace = residuals + max_residuals;
  for (size_t i = 0; i < residual_batches.size(); ++i) {
    float const *const *pointers = state_pointers(i);
    if (pointers == nullptr) {
      continue;
    }
    const ResidualBatch &rb = residual_batches[i];
    CheckEvaluate(rb.Evaluate(stream, workspace, residuals, pointers, cost, nullptr), i);
    cost += rb.GetFactorBatch()->NumActiveFactors();
  }
  return num_costs;
}

}  // namespace cunls
