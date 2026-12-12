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

#include <cstdint>

#include "cunls/common/helper.h"
#include "cunls/common/log.h"
#include "cunls/linear_solver/dense_linear_solver_base.h"

namespace cunls {
namespace {

constexpr int kWarpSize = 32;
constexpr int kScatterThreads = 256;

/// @brief slot[e] = row * n + col for every entry e of a CSR pattern (one warp per row).
template <typename Slot>
__global__ void DenseSlotsCSRKernel(const int *__restrict__ row_offsets,
                                    const int *__restrict__ col_ids, int num_rows,
                                    Slot *__restrict__ slot) {
  const int row = (blockIdx.x * blockDim.x + threadIdx.x) / kWarpSize;
  if (row >= num_rows) return;
  const int lane = threadIdx.x % kWarpSize;
  for (int idx = row_offsets[row] + lane; idx < row_offsets[row + 1]; idx += kWarpSize) {
    slot[idx] = static_cast<Slot>(row) * num_rows + col_ids[idx];
  }
}

/// @brief slot[e] = row * n + col for every value e of a BSR pattern (one CUDA block per block
/// row).
template <typename Slot>
__global__ void DenseSlotsBSRKernel(const int *__restrict__ row_offsets,
                                    const int *__restrict__ col_ids, int block_size, int num_rows,
                                    Slot *__restrict__ slot) {
  const int block_row = blockIdx.x;
  const int row_begin = row_offsets[block_row];
  const int tile_area = block_size * block_size;
  const int total = (row_offsets[block_row + 1] - row_begin) * tile_area;
  for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
    const int tile = row_begin + idx / tile_area;
    const int entry = idx % tile_area;
    const Slot row = static_cast<Slot>(block_row) * block_size + entry / block_size;
    slot[static_cast<size_t>(tile) * tile_area + entry] =
        row * num_rows + col_ids[tile] * block_size + entry % block_size;
  }
}

}  // namespace

bool DenseLinearSolverBase::Analyze(cudaStream_t stream, const Problem & /*problem*/,
                                    const SparsityPattern &pattern) {
  if ((pattern.csr == nullptr) == (pattern.bsr == nullptr)) {
    LogError(
        "DenseLinearSolverBase::Analyze: needs exactly one of a CSR and a BSR pattern (got {}). "
        "Fix: pass SparsityPattern::csr or ::bsr.",
        pattern.csr == nullptr ? "none" : "both");
    return false;
  }
  const int n =
      pattern.csr != nullptr ? static_cast<int>(pattern.csr->NumRows()) : pattern.bsr->NumRows();
  num_rows_ = static_cast<size_t>(n);
  if (dense_matrix_.size() != num_rows_ * num_rows_) {
    dense_matrix_.resize(num_rows_ * num_rows_);
  }
  EnsureBuffersSize(stream, num_rows_);
  // The storage map: entry (row, col) of the pattern is dense element row * n + col.
  wide_slots_ = static_cast<size_t>(n) * n > static_cast<size_t>(INT32_MAX);
  if (pattern.csr != nullptr) {
    const CSRSparseMatrix &csr = *pattern.csr;
    const size_t nnz = csr.NumNonZeros();
    constexpr int kWarpsPerBlock = kScatterThreads / kWarpSize;
    const int blocks = (n + kWarpsPerBlock - 1) / kWarpsPerBlock;
    if (wide_slots_) {
      entry_slot64_.resize(nnz);
      if (n > 0) {
        DenseSlotsCSRKernel<int64_t><<<blocks, kScatterThreads, 0, stream>>>(
            csr.row_offsets.data(), csr.col_ids.data(), n, entry_slot64_.data());
      }
    } else {
      entry_slot_.resize(nnz);
      if (n > 0) {
        DenseSlotsCSRKernel<int><<<blocks, kScatterThreads, 0, stream>>>(
            csr.row_offsets.data(), csr.col_ids.data(), n, entry_slot_.data());
      }
    }
  } else {
    const BSRSparseMatrix &bsr = *pattern.bsr;
    const size_t num_values = bsr.values.size();
    if (wide_slots_) {
      entry_slot64_.resize(num_values);
      if (bsr.num_block_rows > 0) {
        DenseSlotsBSRKernel<int64_t><<<bsr.num_block_rows, kScatterThreads, 0, stream>>>(
            bsr.row_offsets.data(), bsr.col_ids.data(), bsr.block_size, n, entry_slot64_.data());
      }
    } else {
      entry_slot_.resize(num_values);
      if (bsr.num_block_rows > 0) {
        DenseSlotsBSRKernel<int><<<bsr.num_block_rows, kScatterThreads, 0, stream>>>(
            bsr.row_offsets.data(), bsr.col_ids.data(), bsr.block_size, n, entry_slot_.data());
      }
    }
  }
  THROW_ON_CUDA_ERROR(cudaGetLastError());
  return true;
}

SolverMatrixStorage DenseLinearSolverBase::MatrixStorage(cudaStream_t stream) {
  if (dense_matrix_.size() > 0) {
    THROW_ON_CUDA_ERROR(
        cudaMemsetAsync(dense_matrix_.data(), 0, dense_matrix_.size() * sizeof(float), stream));
  }
  if (wide_slots_) {
    return {dense_matrix_.data(), nullptr, entry_slot64_.data()};
  }
  return {dense_matrix_.data(), entry_slot_.data(), nullptr};
}

bool DenseLinearSolverBase::Factorize(cudaStream_t stream, const int * /*row_active*/) {
  factor_failed_ = false;
  if (num_rows_ == 0) {
    return true;
  }
  factor_failed_ = !Factor(stream, static_cast<int>(num_rows_));
  return !factor_failed_;
}

bool DenseLinearSolverBase::Solve(cudaStream_t stream, const dvector<float> &rhs,
                                  dvector<float> &x) {
  if (rhs.size() != num_rows_ || x.size() != num_rows_) {
    LogError(
        "DenseLinearSolverBase::Solve: rhs / x size does not match the analyzed system (got {} "
        "/ {}, expected {}). Fix: call Analyze() with the system's pattern first.",
        rhs.size(), x.size(), num_rows_);
    return false;
  }
  if (num_rows_ == 0) {
    return true;
  }
  if (factor_failed_) {
    // One factorization for every subproblem: a failure leaves no reliable entry.
    THROW_ON_CUDA_ERROR(cudaMemsetAsync(x.data(), 0xff, num_rows_ * sizeof(float), stream));
    return false;
  }
  const bool ok = SolveWithFactors(stream, static_cast<int>(num_rows_), rhs, x);
  if (!ok) {
    THROW_ON_CUDA_ERROR(cudaMemsetAsync(x.data(), 0xff, num_rows_ * sizeof(float), stream));
  }
  return ok;
}

}  // namespace cunls
