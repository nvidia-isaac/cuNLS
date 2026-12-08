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
 * @file sparse_cholesky.cuh
 * @brief Sparse Cholesky solver: definitions (header-only; include from a CUDA source).
 * See cunls/linear_solver/sparse_cholesky.h for the API.
 */

#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <vector>

#include "cunls/common/kernel_status.h"
#include "cunls/linear_solver/sparse_cholesky.h"
#include "cunls/linear_solver/sparse_cholesky_analysis.h"
#include "cunls/linear_solver/sparse_cholesky_kernels.cuh"

namespace cunls {
namespace kernels {
namespace detail {

/** @brief Scratch offsets of AnalyzeSparseCholesky (256-byte aligned int arrays). */
struct AnalysisScratch {
  size_t flag, supervariable, first_row, count, offsets, adjacency, total;
};

inline AnalysisScratch AnalysisLayout(int n, int64_t nnz) {
  AnalysisScratch s{};
  size_t at = 0;
  auto take = [&at](size_t ints) {
    const size_t offset = at;
    at += (ints * sizeof(int) + 255) / 256 * 256;
    return offset;
  };
  const size_t un = static_cast<size_t>(n);
  s.flag = take(un);
  s.supervariable = take(un);
  s.first_row = take(un);
  s.count = take(un);
  s.offsets = take(un + 1);
  s.adjacency = take(static_cast<size_t>(nnz));
  s.total = at;
  return s;
}

/** @brief The device arguments of the numeric phase. */
inline cholesky::Args MakeArgs(const SparseCholeskyArrays &a, const int *row_active) {
  return cholesky::Args{a.panels,   a.below_rows,  a.runs,    a.relmap,   a.perm,
                        row_active, a.original,    a.factor,  a.diagonal, a.work,
                        a.solution, a.accumulator, a.counter, a.failure};
}

using KernelFn = void (*)(cholesky::Args, const CholeskyTask *, int);

/** @brief The kernel of a launch: its phase and executor (a CTA per task, or a warp). */
inline KernelFn KernelOf(const CholeskyLaunch &launch) {
  using namespace kernels;
  const int w = launch.warp_width;
  switch (launch.phase) {
    case CholeskyPhase::kFactor:
      return w == 0    ? FactorKernel<>
             : w == 8  ? FactorKernelByWarp<8>
             : w == 16 ? FactorKernelByWarp<16>
                       : FactorKernelByWarp<32>;
    case CholeskyPhase::kUpdate:
      return w == 0    ? UpdateKernel<>
             : w == 8  ? UpdateKernelByWarp<8>
             : w == 16 ? UpdateKernelByWarp<16>
                       : UpdateKernelByWarp<32>;
    case CholeskyPhase::kBackward:
      return w == 0    ? BackwardKernel<>
             : w == 8  ? BackwardKernelByWarp<8>
             : w == 16 ? BackwardKernelByWarp<16>
                       : BackwardKernelByWarp<32>;
  }
  return nullptr;
}

template <typename T>
Status Upload(void *base, size_t offset, const std::vector<T> &host, cudaStream_t stream) {
  if (host.empty()) {
    return Status::kSuccess;
  }
  return Check(cudaMemcpyAsync(static_cast<char *>(base) + offset, host.data(),
                               host.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
}

}  // namespace detail

inline size_t AnalysisScratchBytes(const CsrPattern &pattern) {
  return detail::AnalysisLayout(pattern.n, pattern.nnz).total;
}

inline Status AnalyzeSparseCholeskyBlocks(int n, int num_blocks, const int *block_start,
                                          const int *adjacency_offsets, const int *adjacency,
                                          SparseCholeskyPlan *plan) {
  if (plan == nullptr || n < 0 || num_blocks < 0) {
    return Status::kInvalidValue;
  }
  if (n > 0 && (block_start == nullptr || adjacency_offsets == nullptr)) {
    return Status::kInvalidValue;
  }
  if (n == 0) {
    *plan = SparseCholeskyPlan(detail::AnalyzeCholesky(0, {0}, {0}, {}));
    return Status::kSuccess;
  }
  if (block_start[0] != 0 || block_start[num_blocks] != n) {
    return Status::kInvalidValue;
  }
  const std::vector<int> start(block_start, block_start + num_blocks + 1);
  const std::vector<int> offsets(adjacency_offsets, adjacency_offsets + num_blocks + 1);
  const std::vector<int> adj(adjacency, adjacency + offsets.back());
  *plan = SparseCholeskyPlan(detail::AnalyzeCholesky(n, start, offsets, adj));
  return Status::kSuccess;
}

inline Status AnalyzeSparseCholesky(const CsrPattern &pattern, void *scratch, size_t scratch_bytes,
                                    cudaStream_t stream, SparseCholeskyPlan *plan) {
  using namespace detail::kernels;
  const int n = pattern.n;
  if (plan == nullptr || n < 0) {
    return Status::kInvalidValue;
  }
  if (n == 0) {
    return AnalyzeSparseCholeskyBlocks(0, 0, nullptr, nullptr, nullptr, plan);
  }
  if (pattern.row_offsets == nullptr || pattern.col_ids == nullptr) {
    return Status::kInvalidValue;
  }
  const detail::AnalysisScratch s = detail::AnalysisLayout(n, pattern.nnz);
  if (scratch == nullptr || scratch_bytes < s.total) {
    return Status::kWorkspaceTooSmall;
  }
  char *base = static_cast<char *>(scratch);
  int *flag = reinterpret_cast<int *>(base + s.flag);
  int *supervariable = reinterpret_cast<int *>(base + s.supervariable);
  int *first_row = reinterpret_cast<int *>(base + s.first_row);
  int *count = reinterpret_cast<int *>(base + s.count);
  int *offsets = reinterpret_cast<int *>(base + s.offsets);
  int *adjacency = reinterpret_cast<int *>(base + s.adjacency);
  const int *ro = pattern.row_offsets, *ci = pattern.col_ids;

  // Supervariables: consecutive rows with identical patterns (one warp per row).
  SupervariableKernel<>
      <<<detail::GridSize(32 * static_cast<size_t>(n), kThreads), kThreads, 0, stream>>>(n, ro, ci,
                                                                                         flag);
  CUNLS_KERNELS_CUDA(cudaPeekAtLastError());
  std::vector<int> h_flag(n), h_supervariable(n), start{0};
  CUNLS_KERNELS_CUDA(
      cudaMemcpyAsync(h_flag.data(), flag, n * sizeof(int), cudaMemcpyDeviceToHost, stream));
  CUNLS_KERNELS_CUDA(cudaStreamSynchronize(stream));
  for (int i = 0; i < n; ++i) {
    if (i > 0 && h_flag[i]) {
      start.push_back(i);
    }
    h_supervariable[i] = static_cast<int>(start.size()) - 1;
  }
  const int nb = static_cast<int>(start.size());
  start.push_back(n);
  CUNLS_KERNELS_CUDA(cudaMemcpyAsync(supervariable, h_supervariable.data(), n * sizeof(int),
                                     cudaMemcpyHostToDevice, stream));
  CUNLS_KERNELS_CUDA(
      cudaMemcpyAsync(first_row, start.data(), nb * sizeof(int), cudaMemcpyHostToDevice, stream));

  // Their graph: count the neighbors, then write them (one warp per supervariable).
  const unsigned grid = detail::GridSize(32 * static_cast<size_t>(nb), kThreads);
  AdjacencyKernel<><<<grid, kThreads, 0, stream>>>(nb, first_row, ro, ci, supervariable, nullptr,
                                                   count, nullptr);
  CUNLS_KERNELS_CUDA(cudaPeekAtLastError());
  std::vector<int> h_count(nb), h_offsets{0};
  CUNLS_KERNELS_CUDA(
      cudaMemcpyAsync(h_count.data(), count, nb * sizeof(int), cudaMemcpyDeviceToHost, stream));
  CUNLS_KERNELS_CUDA(cudaStreamSynchronize(stream));
  for (int v = 0; v < nb; ++v) {
    h_offsets.push_back(h_offsets.back() + h_count[v]);
  }
  std::vector<int> h_adjacency(h_offsets.back());
  if (!h_adjacency.empty()) {
    CUNLS_KERNELS_CUDA(cudaMemcpyAsync(offsets, h_offsets.data(), (nb + 1) * sizeof(int),
                                       cudaMemcpyHostToDevice, stream));
    AdjacencyKernel<><<<grid, kThreads, 0, stream>>>(nb, first_row, ro, ci, supervariable, offsets,
                                                     nullptr, adjacency);
    CUNLS_KERNELS_CUDA(cudaPeekAtLastError());
    CUNLS_KERNELS_CUDA(cudaMemcpyAsync(h_adjacency.data(), adjacency,
                                       h_adjacency.size() * sizeof(int), cudaMemcpyDeviceToHost,
                                       stream));
    CUNLS_KERNELS_CUDA(cudaStreamSynchronize(stream));
  }
  *plan = SparseCholeskyPlan(detail::AnalyzeCholesky(n, start, h_offsets, h_adjacency));
  return Status::kSuccess;
}

inline Status SparseCholesky::Create(const SparseCholeskyPlan &plan_wrapper,
                                     const CsrPattern &pattern, void *workspace,
                                     size_t workspace_bytes, cudaStream_t stream,
                                     SparseCholesky *out) {
  using namespace detail::kernels;
  using detail::CholeskyPanel;
  const detail::CholeskyPlan &plan = plan_wrapper.Detail();
  if (out == nullptr || pattern.n != plan.n) {
    return Status::kInvalidValue;
  }
  const int n = plan.n;
  if (n > 0 && (pattern.row_offsets == nullptr || pattern.col_ids == nullptr)) {
    return Status::kInvalidValue;
  }
  const detail::CholeskyWorkspaceLayout l = detail::CholeskyLayout(plan, pattern.nnz);
  if (l.total > 0 && (workspace == nullptr || workspace_bytes < l.total)) {
    return Status::kWorkspaceTooSmall;
  }
  char *base = static_cast<char *>(workspace);
  auto at = [base](size_t offset) { return static_cast<void *>(base + offset); };
  SparseCholesky s;
  s.plan_ = &plan_wrapper;
  s.nnz_ = pattern.nnz;
  SparseCholeskyArrays &a = s.arrays_;
  a.perm = static_cast<const int *>(at(l.perm));
  a.panels = static_cast<const CholeskyPanel *>(at(l.panels));
  a.below_rows = static_cast<const int *>(at(l.below_rows));
  a.runs = static_cast<const detail::CholeskyRun *>(at(l.runs));
  a.relmap = static_cast<const int *>(at(l.relmap));
  a.tasks = static_cast<const detail::CholeskyTask *>(at(l.tasks));
  a.entry_map = l.wide ? nullptr : static_cast<int *>(at(l.entry_map));
  a.entry_map64 = l.wide ? static_cast<int64_t *>(at(l.entry_map)) : nullptr;
  a.factor = static_cast<float *>(at(l.factor));
  a.diagonal = static_cast<float *>(at(l.diagonal));
  a.original = static_cast<float *>(at(l.original));
  a.work = static_cast<float *>(at(l.work));
  a.solution = static_cast<float *>(at(l.solution));
  a.accumulator = static_cast<float *>(at(l.accumulator));
  a.counter = static_cast<int *>(at(l.counter));
  a.failure = static_cast<int *>(at(l.failure));
  const size_t np = plan.panels.size();
  const bool updated = std::any_of(plan.panels.begin(), plan.panels.end(),
                                   [](const CholeskyPanel &panel) { return !panel.leaf; });
  int64_t *diagonal_slot = updated ? static_cast<int64_t *>(at(l.diagonal_slot)) : nullptr;
  a.diagonal_slot = diagonal_slot;

  CUNLS_KERNELS_RETURN_IF_ERROR(detail::Upload(workspace, l.perm, plan.perm, stream));
  CUNLS_KERNELS_RETURN_IF_ERROR(detail::Upload(workspace, l.panels, plan.panels, stream));
  CUNLS_KERNELS_RETURN_IF_ERROR(detail::Upload(workspace, l.below_rows, plan.below_rows, stream));
  CUNLS_KERNELS_RETURN_IF_ERROR(detail::Upload(workspace, l.runs, plan.runs, stream));
  CUNLS_KERNELS_RETURN_IF_ERROR(detail::Upload(workspace, l.tasks, plan.tasks, stream));

  std::vector<int> iperm(n), col_panel(n);
  if (n > 0) {
    // Setup temporaries in buffers the numeric phase overwrites anyway: per permuted column, its
    // diagonal entry of A (work), the inverse permutation (solution), its panel (original).
    int *diagonal_index = reinterpret_cast<int *>(a.work);
    int *d_iperm = reinterpret_cast<int *>(a.solution);
    int *d_col_panel = reinterpret_cast<int *>(a.original);
    CUNLS_KERNELS_CUDA(cudaMemsetAsync(diagonal_index, 0xFF, n * sizeof(int), stream));
    for (int c = 0; c < n; ++c) {
      iperm[plan.perm[c]] = c;
    }
    for (size_t p = 0; p < np; ++p) {
      const CholeskyPanel &panel = plan.panels[p];
      std::fill(col_panel.begin() + panel.col, col_panel.begin() + panel.col + panel.width,
                static_cast<int>(p));
    }
    CUNLS_KERNELS_CUDA(
        cudaMemcpyAsync(d_iperm, iperm.data(), n * sizeof(int), cudaMemcpyHostToDevice, stream));
    CUNLS_KERNELS_CUDA(cudaMemcpyAsync(d_col_panel, col_panel.data(), n * sizeof(int),
                                       cudaMemcpyHostToDevice, stream));
    // Where each entry of A goes in the factor (one warp per row).
    const unsigned grid = detail::GridSize(32 * static_cast<size_t>(n), kThreads);
    if (l.wide) {
      AssemblyMapKernel<<<grid, kThreads, 0, stream>>>(n, pattern.row_offsets, pattern.col_ids,
                                                       d_iperm, d_col_panel, a.panels, a.below_rows,
                                                       a.entry_map64, diagonal_index);
    } else {
      AssemblyMapKernel<<<grid, kThreads, 0, stream>>>(n, pattern.row_offsets, pattern.col_ids,
                                                       d_iperm, d_col_panel, a.panels, a.below_rows,
                                                       a.entry_map, diagonal_index);
    }
    CUNLS_KERNELS_CUDA(cudaPeekAtLastError());
    // Where A's diagonal entry of each column of an updated panel lands (the zero-pivot test
    // reads a copy; a leaf panel reads its own).
    if (updated) {
      const unsigned g = detail::GridSize(n, kThreads);
      if (l.wide) {
        DiagonalSlotKernel<<<g, kThreads, 0, stream>>>(n, diagonal_index, a.entry_map64,
                                                       d_col_panel, a.panels, diagonal_slot);
      } else {
        DiagonalSlotKernel<<<g, kThreads, 0, stream>>>(n, diagonal_index, a.entry_map, d_col_panel,
                                                       a.panels, diagonal_slot);
      }
      CUNLS_KERNELS_CUDA(cudaPeekAtLastError());
    }
  }
  if (!plan.runs.empty()) {
    RelmapKernel<><<<detail::GridSize(32 * plan.runs.size(), kThreads), kThreads, 0, stream>>>(
        static_cast<int>(plan.runs.size()), a.runs, a.panels, a.below_rows,
        const_cast<int *>(a.relmap));
    CUNLS_KERNELS_CUDA(cudaPeekAtLastError());
  }
  if (n > 0) {
    CUNLS_KERNELS_CUDA(cudaMemsetAsync(a.accumulator, 0, n * sizeof(float), stream));
  }
  if (np > 0) {
    CUNLS_KERNELS_CUDA(cudaMemsetAsync(a.counter, 0, np * sizeof(int), stream));
  }
  CUNLS_KERNELS_CUDA(cudaMemsetAsync(a.failure, 0, sizeof(int), stream));
  CUNLS_KERNELS_CUDA(cudaStreamSynchronize(stream));  // the host temporaries go out of scope
  *out = s;
  return Status::kSuccess;
}

inline Status SparseCholesky::Clear(cudaStream_t stream) const {
  const int64_t size = FactorSize();
  if (size == 0) {
    return Status::kSuccess;
  }
  return detail::Check(cudaMemsetAsync(arrays_.factor, 0, size * sizeof(float), stream));
}

inline Status SparseCholesky::ResetFailure(cudaStream_t stream) const {
  if (arrays_.failure == nullptr) {
    return Status::kInvalidValue;
  }
  return detail::Check(cudaMemsetAsync(arrays_.failure, 0, sizeof(int), stream));
}

inline Status SparseCholesky::Assemble(const float *csr_values, cudaStream_t stream) const {
  if (nnz_ == 0) {
    return Status::kSuccess;
  }
  if (csr_values == nullptr) {
    return Status::kInvalidValue;
  }
  const unsigned grid = detail::GridSize(static_cast<size_t>(nnz_), cholesky::kThreads);
  if (arrays_.entry_map64 != nullptr) {
    detail::kernels::ScatterKernel<<<grid, cholesky::kThreads, 0, stream>>>(
        nnz_, arrays_.entry_map64, csr_values, arrays_.factor);
  } else {
    detail::kernels::ScatterKernel<<<grid, cholesky::kThreads, 0, stream>>>(
        nnz_, arrays_.entry_map, csr_values, arrays_.factor);
  }
  return detail::Check(cudaPeekAtLastError());
}

inline Status SparseCholesky::FactorAndSolve(const float *rhs, float *x, cudaStream_t stream,
                                             const int *row_active) const {
  using namespace detail::kernels;
  if (plan_ == nullptr) {
    return Status::kInvalidValue;
  }
  const detail::CholeskyPlan &plan = plan_->Detail();
  const int n = plan.n;
  if (n == 0) {
    return Status::kSuccess;
  }
  if (rhs == nullptr || x == nullptr) {
    return Status::kInvalidValue;
  }
  const SparseCholeskyArrays &a = arrays_;
  // The permuted right-hand side, and A's diagonal (zero-pivot test) before any update.
  PermuteKernel<><<<detail::GridSize(n, kThreads), kThreads, 0, stream>>>(
      n, a.perm, rhs, a.work, a.diagonal_slot, a.factor, a.original);
  // The plan's program: factorization and forward substitution level by level, then the
  // backward substitution.
  const cholesky::Args args = detail::MakeArgs(a, row_active);
  // Each kernel's prologue may overlap its predecessor (programmatic dependent launch).
  cudaLaunchAttribute overlap = {};
  overlap.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  overlap.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t config = {};
  config.stream = stream;
  config.attrs = &overlap;
  config.numAttrs = 1;
  for (const detail::CholeskyLaunch &launch : plan.program) {
    const bool warp = launch.warp_width != 0;
    config.gridDim =
        dim3(warp ? detail::GridSize(launch.num_tasks, kWarpsPerBlock) : launch.num_tasks);
    config.blockDim = dim3(warp ? 32 * kWarpsPerBlock : kThreads);
    CUNLS_KERNELS_CUDA(cudaLaunchKernelEx(&config, detail::KernelOf(launch), args,
                                          a.tasks + launch.first_task, launch.num_tasks));
  }
  UnpermuteKernel<>
      <<<detail::GridSize(n, kThreads), kThreads, 0, stream>>>(n, a.perm, a.solution, x);
  return detail::Check(cudaPeekAtLastError());
}

}  // namespace kernels
}  // namespace cunls
