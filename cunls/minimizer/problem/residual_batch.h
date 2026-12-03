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

#include <cuda_runtime.h>

#include <cstddef>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "cunls/common/types.h"
#include "cunls/factor/factor_batch.h"
#include "cunls/robustifier/loss_function_batch.h"

namespace cunls {

/**
 * @brief Throws if a FactorBatch / ResidualBatch evaluation reported failure
 * (`Evaluate` returned false): the minimizers stop instead of optimizing on
 * unwritten residuals.
 */
inline void CheckEvaluate(bool ok, size_t residual_batch_index) {
  if (!ok) {
    throw std::runtime_error("Evaluate failed for residual batch " +
                             std::to_string(residual_batch_index) +
                             ": its FactorBatch::Evaluate() returned false (for a custom Python "
                             "factor: evaluate() returned False or raised).");
  }
}

/**
 * @brief Returns the byte size of device scratch needed for one
 * ResidualBatch::Evaluate call.
 *
 * Layout: `num_residuals` consecutive `float` squared norms, then padding to
 * `alignof(float3)`, then `num_residuals` consecutive `float3` values (rho
 * triplets). Caller must provide a device buffer of at least this many bytes,
 * interpreted as `float*` to the first element for the API.
 *
 * @param num_residuals Number of factors (same as `FactorBatch::NumActiveFactors()`
 * for this batch).
 */
inline size_t ResidualBatchWorkspaceSizeBytes(size_t num_residuals) {
  const size_t sq_bytes = num_residuals * sizeof(float);
  const size_t align = alignof(float3);
  const size_t rho_offset = (sq_bytes + align - 1u) / align * align;
  return rho_offset + num_residuals * sizeof(float3);
}

/**
 * @brief Same scratch as `ResidualBatchWorkspaceSizeBytes`, expressed in
 * `float` elements (rounded up).
 *
 * Use this when sub-allocating inside a larger `float` arena (e.g.
 * EvaluateFactorCosts' buffer).
 */
inline size_t ResidualBatchWorkspaceNumFloats(size_t num_residuals) {
  return (ResidualBatchWorkspaceSizeBytes(num_residuals) + sizeof(float) - 1u) / sizeof(float);
}

/**
 * @brief Wraps a factor batch with an optional loss function for evaluation.
 *
 * ResidualBatch combines a FactorBatch (which computes residuals and
 * Jacobians) with an optional LossFunctionBatch (for robust estimation).
 * During evaluation, it computes residuals, applies the loss function to
 * scale residuals and Jacobians, and optionally computes per-residual costs.
 */
class ResidualBatch {
 public:
  /**
   * @brief Constructs a residual batch from a factor batch and loss function.
   *
   * @param factor_batch Pointer to the factor batch (not owned).
   * @param loss_function Pointer to the loss function batch, or nullptr for
   *                      trivial (identity) loss (not owned).
   */
  ResidualBatch(FactorBatch *factor_batch, LossFunctionBatch *loss_function);

  /**
   * @brief Evaluates residuals, Jacobians, and/or cost for the given state
   * pointers.
   *
   * @param stream CUDA stream used for all kernels launched by this call
   * (factor, loss, scaling).
   * @param workspace Device pointer to scratch memory on the **same stream's
   * device**. Must not alias `residuals`, `jacobians`, or `cost` ranges used by
   * this call. Minimum size: `ResidualBatchWorkspaceSizeBytes(NumActiveFactors())`
   * bytes (or `ResidualBatchWorkspaceNumFloats(NumActiveFactors())` floats in a
   * `float` arena); layout: the first `NumActiveFactors()` floats hold per-factor
   * squared L2 norms, then aligned `float3` rho values written by the loss
   * batch (unused without a loss function).
   * @param residuals Device array of length `NumActiveFactors() * ResidualsSize()`,
   * row-major packed residual vectors (one block of length `ResidualsSize()`
   * per factor). Written by the factor batch, then scaled in place when a
   * non-trivial loss is set. Must not be `nullptr`.
   * @param state_pointers Device array of `float*` with length matching
   * `FactorBatch::Evaluate` requirements (one pointer per factor instance into
   * states). Ownership of pointed-to memory is unchanged. Must not be
   * `nullptr`.
   * @param cost Optional. If non-null, device array of length `NumActiveFactors()`
   * filled with `0.5 * rho(||r_i||^2).x` per factor after the loss is applied
   * (trivial loss: `0.5*s`).
   * @param jacobians Optional. If non-null, Jacobian values for this batch in
   * the same layout as `FactorBatch::Evaluate`: row-major with dimensions
   *                  `(NumActiveFactors() * ResidualsSize())` rows and
   * `sum(StateSizes())` columns (one row block of height `ResidualsSize()`
   * per factor). Written by the factor batch then scaled when a non-trivial
   * loss is set.
   * @param factor_ids Factor of each item, forwarded to FactorBatch::Evaluate
   * (nullptr: item t uses factor t % NumActiveFactors()).
   * @param num_factor_ids Item count n, forwarded to FactorBatch::Evaluate (0
   * means NumActiveFactors()). Every "per factor" size above becomes "per item":
   * workspace for n entries, residuals / cost / Jacobians for n items.
   * @return True on success.
   */
  bool Evaluate(cudaStream_t stream, float *workspace, float *residuals,
                float const *const *state_pointers, float *cost, float *jacobians,
                const int *factor_ids = nullptr, size_t num_factor_ids = 0) const;

  /**
   * @brief Applies this batch's loss function to an already-computed raw
   * (pre-loss) residual/Jacobian pair, in place.
   *
   * Factors out exactly the post-`FactorBatch::Evaluate` tail of `Evaluate`
   * (loss evaluation, residual scaling, Jacobian scaling, cost extraction) so
   * callers that compute raw residuals/Jacobians through a path other than
   * this class's `Evaluate` (e.g. numeric-diff Jacobians, which call
   * `FactorBatch::Evaluate` directly) can still apply the exact same loss
   * handling `Evaluate` would have applied. Without a loss function
   * (`GetLossFunction() == nullptr`) only the cost is written, if requested.
   *
   * @param stream CUDA stream used for all kernels launched by this call.
   * @param workspace Device scratch; same sizing contract as `Evaluate`'s
   * `workspace` parameter.
   * @param residuals Device array of raw residuals (`NumActiveFactors() *
   * ResidualsSize()` floats), scaled in place.
   * @param cost Optional device array of length `NumActiveFactors()`, filled if
   * non-null.
   * @param jacobians Optional raw Jacobian blocks (same layout as
   * `FactorBatch::Evaluate`), scaled in place if non-null.
   * @return True on success.
   */
  bool ApplyLoss(cudaStream_t stream, float *workspace, float *residuals, float *cost,
                 float *jacobians) const;

  /**
   * @brief Maps cotangents of the loss-scaled residuals (the rows Evaluate()
   * returns) to cotangents of the raw residuals: r̄_raw = C r̄ per factor, with
   * C the correction Evaluate() applies to each Jacobian column (the Triggs
   * correction, symmetric). Used by SolutionGradient::Backward. Without a loss
   * function C = I and nothing is done.
   *
   * @param stream CUDA stream.
   * @param workspace Scratch; ResidualBatchWorkspaceSizeBytes(NumActiveFactors()).
   * @param raw_residuals The raw residuals of every active factor (natural
   *        order) at the states of the cotangents; overwritten (squared norms
   *        are taken in place of a copy).
   * @param cotangents NumActiveFactors() x ResidualsSize() cotangents, mapped in place.
   */
  void PullBackCotangents(cudaStream_t stream, float *workspace, float *raw_residuals,
                          float *cotangents) const;

 private:
  /** @brief ApplyLoss over `num_items` residual blocks. */
  bool ApplyLossToItems(cudaStream_t stream, float *workspace, float *residuals, float *cost,
                        float *jacobians, size_t num_items) const;

 public:
  /**
   * @brief Gets the factor batch.
   *
   * @return Pointer to the associated factor batch.
   */
  FactorBatch *GetFactorBatch() const { return factor_batch_; }

  /**
   * @brief Gets the loss function batch.
   *
   * @return Pointer to the associated loss function batch, or nullptr if none.
   */
  LossFunctionBatch *GetLossFunction() const { return loss_function_; }

 private:
  FactorBatch *factor_batch_ = nullptr;         ///< Factor batch.
  LossFunctionBatch *loss_function_ = nullptr;  ///< Optional loss function batch.
};

/**
 * @brief Evaluates the per-factor costs ½ ρ(‖r‖²) of several residual batches
 * into one buffer (no Jacobians; asynchronous on `stream`).
 *
 * Residual batch i is evaluated when `state_pointers(i)` is not null; its
 * NumActiveFactors() costs follow those of the evaluated batches before it at
 * the front of `buffer`, which is grown as needed and also holds the residuals
 * and the loss workspace behind the costs.
 *
 * @param stream CUDA stream.
 * @param residual_batches The batches, e.g. Problem::GetResidualBatches().
 * @param state_pointers Device state-pointer table of batch i (FactorBatch::Evaluate),
 *        or nullptr to skip the batch.
 * @param[in,out] buffer Scratch; on return its first floats are the costs.
 * @return Number of costs written.
 * @throws std::runtime_error if an evaluation fails (CheckEvaluate).
 */
size_t EvaluateFactorCosts(cudaStream_t stream, const std::vector<ResidualBatch> &residual_batches,
                           const std::function<float const *const *(size_t)> &state_pointers,
                           dvector<float> &buffer);

}  // namespace cunls
