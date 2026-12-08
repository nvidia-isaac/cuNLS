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
 * @file sparse_cholesky.h
 * @brief Sparse Cholesky solver for symmetric positive (semi)definite systems
 * A x = b with a block-sparse pattern: types and declarations (plain C++).
 *
 * The workflow has three steps, in the style of CUB (no hidden allocation, no hidden
 * synchronization in the numeric phase):
 *
 *   1. Analyze (host, once per sparsity pattern): AnalyzeSparseCholesky reads the pattern from
 *      the device, finds a fill-reducing ordering, supernodes, panels and a level schedule, and
 *      returns a SparseCholeskyPlan. It synchronizes the stream.
 *   2. Bind (once per pattern): SparseCholesky::Create lays the plan out in a workspace the
 *      caller allocates (SparseCholeskyPlan::WorkspaceBytes) and builds the map of A's entries
 *      into the factor. It synchronizes the stream.
 *   3. Solve (every iteration, stream-ordered, graph-capturable): write A's values (Assemble
 *      from CSR values, or a custom kernel writing through EntryMap), then FactorAndSolve.
 *
 * This header only declares; the definitions are in cunls/linear_solver/sparse_cholesky.cuh,
 * which a CUDA source file includes. Plain C++ code can hold the objects with this header.
 * BlockSparseCholeskySolver is its one user.
 */

#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <utility>

#include "cunls/common/kernel_status.h"
#include "cunls/linear_solver/sparse_cholesky_plan.h"

namespace cunls {
namespace kernels {

/**
 * @brief The pattern of a symmetric matrix in CSR form, in device memory: both triangles and
 * the diagonal, column indices sorted ascending within a row (int32 indices).
 */
struct CsrPattern {
  int n = 0;                         ///< Rows (= columns).
  int64_t nnz = 0;                   ///< Stored entries (both triangles).
  const int *row_offsets = nullptr;  ///< n + 1 offsets.
  const int *col_ids = nullptr;      ///< nnz column indices.
};

/** @brief The analysis of a pattern (host): what Create and FactorAndSolve execute. */
class SparseCholeskyPlan {
 public:
  SparseCholeskyPlan() = default;
  explicit SparseCholeskyPlan(detail::CholeskyPlan plan) : plan_(std::move(plan)) {}

  /** @brief Matrix size n. */
  int Size() const { return plan_.n; }
  /** @brief Device memory Create needs for a pattern of @p nnz stored entries. */
  inline size_t WorkspaceBytes(int64_t nnz) const;
  /** @brief Floats of the factor storage (the panels of L). */
  int64_t FactorSize() const { return plan_.factor_size; }
  /** @brief Panels of the factor (groups of at most 64 columns). */
  int NumPanels() const { return static_cast<int>(plan_.panels.size()); }
  /** @brief Levels of the schedule: sequential steps of the factorization. */
  int NumLevels() const { return plan_.num_levels; }
  /** @brief Kernel launches of one FactorAndSolve (plus a permutation before and after). */
  int NumLaunches() const { return static_cast<int>(plan_.program.size()); }
  /** @brief Factorization flops (multiply-add counted as 2). */
  double Flops() const { return plan_.flops; }
  /** @brief The fill-reducing ordering chosen ("minimum degree" or "nested dissection"). */
  const char *Ordering() const { return plan_.ordering; }
  /** @brief The full analysis: panels, runs, tasks and the launch program. */
  const detail::CholeskyPlan &Detail() const { return plan_; }

 private:
  detail::CholeskyPlan plan_;
};

/**
 * @brief Analyzes a pattern on the device (step 1).
 *
 * Finds the supervariables (consecutive rows with identical patterns, e.g. the tangent block of
 * a state) and their graph on the device, then analyzes the graph on the host. Synchronizes
 * @p stream.
 *
 * @param pattern The pattern (device).
 * @param scratch Device memory of at least AnalysisScratchBytes(pattern) bytes, free again when
 *        the call returns.
 * @param[out] plan Receives the analysis.
 */
inline Status AnalyzeSparseCholesky(const CsrPattern &pattern, void *scratch, size_t scratch_bytes,
                                    cudaStream_t stream, SparseCholeskyPlan *plan);

/** @brief Device scratch memory AnalyzeSparseCholesky needs for @p pattern. */
inline size_t AnalysisScratchBytes(const CsrPattern &pattern);

/**
 * @brief Analyzes a pattern given as blocks on the host (step 1, no device work): the caller
 * already knows its blocks (e.g. one per state) and their graph.
 *
 * @param n Matrix size.
 * @param num_blocks Blocks.
 * @param block_start First column of every block, then n (num_blocks + 1 entries).
 * @param adjacency_offsets Per block: its neighbors in @p adjacency (num_blocks + 1 entries).
 * @param adjacency Neighbor blocks, without the block itself.
 * @param[out] plan Receives the analysis.
 *
 * The pattern later passed to Create must have exactly this block structure.
 */
inline Status AnalyzeSparseCholeskyBlocks(int n, int num_blocks, const int *block_start,
                                          const int *adjacency_offsets, const int *adjacency,
                                          SparseCholeskyPlan *plan);

/** @brief The device arrays of a bound factorization (all inside the workspace). */
struct SparseCholeskyArrays {
  const int *perm = nullptr;                      ///< Permuted column -> original column.
  const detail::CholeskyPanel *panels = nullptr;  ///< The panels.
  const int *below_rows = nullptr;                ///< Below rows of all panels.
  const detail::CholeskyRun *runs = nullptr;      ///< Update runs.
  const int *relmap = nullptr;                    ///< Target positions of the runs' rows.
  const detail::CholeskyTask *tasks = nullptr;    ///< Tasks of the launch program.
  int *entry_map = nullptr;                       ///< Per CSR entry: factor offset or -1 (32-bit).
  int64_t *entry_map64 = nullptr;          ///< The same, for a factor of more than 2^31 entries.
  const int64_t *diagonal_slot = nullptr;  ///< Per permuted column: A's diagonal in the factor.
  float *factor = nullptr;                 ///< The panels of L (column-major).
  float *diagonal = nullptr;               ///< Factored diagonal blocks L_D.
  float *original = nullptr;               ///< Per column: A's diagonal before the updates.
  float *work = nullptr;                   ///< Permuted right-hand side.
  float *solution = nullptr;               ///< Permuted solution.
  float *accumulator = nullptr;            ///< Backward substitution partial sums.
  int *counter = nullptr;                  ///< Backward substitution: finished CTAs per panel.
  int *failure = nullptr;                  ///< Set by a non-positive or non-finite pivot.
};

/**
 * @brief A factorization bound to a workspace (step 2) and its numeric phase (step 3).
 *
 * A non-owning view: the plan and the workspace must outlive it. Copies share the workspace.
 */
class SparseCholesky {
 public:
  SparseCholesky() = default;

  /**
   * @brief Lays the plan out in @p workspace and builds the map of A's entries into the factor.
   * Synchronizes @p stream.
   *
   * @param plan The analysis of @p pattern's structure.
   * @param pattern The pattern (device), the one analyzed.
   * @param workspace Device memory of at least plan.WorkspaceBytes(pattern.nnz) bytes,
   *        256-byte aligned (cudaMalloc memory is).
   */
  static inline Status Create(const SparseCholeskyPlan &plan, const CsrPattern &pattern,
                              void *workspace, size_t workspace_bytes, cudaStream_t stream,
                              SparseCholesky *out);

  /** @brief Matrix size n. */
  int Size() const { return plan_ != nullptr ? plan_->Size() : 0; }

  /**
   * @brief The factor storage: Assemble or a custom kernel writes A's lower triangle here
   * (through EntryMap), FactorAndSolve overwrites it with L. Clear() zeroes it.
   */
  float *FactorValues() const { return arrays_.factor; }
  /** @brief Floats of FactorValues(). */
  int64_t FactorSize() const { return plan_ != nullptr ? plan_->FactorSize() : 0; }

  /**
   * @brief Per stored entry e of the CSR pattern: the offset in FactorValues() of A(i, j) if it
   * is in the (permuted) lower triangle, else -1. Null when the factor has more than 2^31
   * entries: then EntryMap64().
   */
  const int *EntryMap() const { return arrays_.entry_map; }
  /** @brief EntryMap() for a factor of more than 2^31 entries, else null. */
  const int64_t *EntryMap64() const { return arrays_.entry_map64; }

  /** @brief Device int, nonzero after a factorization met a clearly negative or non-finite
   * pivot; stays set until ResetFailure(). */
  const int *Failure() const { return arrays_.failure; }

  /** @brief All device arrays, for engines that launch the device part themselves. */
  const SparseCholeskyArrays &Arrays() const { return arrays_; }
  /** @brief The plan this factorization was created from. */
  const SparseCholeskyPlan *Plan() const { return plan_; }

  /** @brief Zeroes the factor storage (fill-in must start at zero). */
  inline Status Clear(cudaStream_t stream) const;
  /** @brief Writes A's values (CSR order, @p nnz entries of the bound pattern) into the factor. */
  inline Status Assemble(const float *csr_values, cudaStream_t stream) const;
  /** @brief Clears the failure flag. */
  inline Status ResetFailure(cudaStream_t stream) const;

  /**
   * @brief Factors A = L Lᵀ (the values in FactorValues()) and solves A x = b.
   *
   * Stream-ordered, no host synchronization: it can be captured in a CUDA graph. A pivot within
   * 1e-5 of its original diagonal entry is a rank deficiency: its unknown is fixed at zero
   * (consistent semidefinite systems, e.g. a free gauge). A clearly negative or non-finite pivot
   * sets Failure().
   *
   * @param rhs b (device, n floats); may alias @p x.
   * @param x The solution (device, n floats).
   * @param row_active Per row: nonzero if needed, or null for all. Panels whose rows are all idle
   *        are skipped (exact when idle rows form whole connected components, e.g. finished
   *        independent subproblems); their unknowns are zero.
   */
  inline Status FactorAndSolve(const float *rhs, float *x, cudaStream_t stream,
                               const int *row_active = nullptr) const;

 private:
  const SparseCholeskyPlan *plan_ = nullptr;
  int64_t nnz_ = 0;
  SparseCholeskyArrays arrays_;
};

namespace detail {

/** @brief Byte offsets of the arrays of a SparseCholesky in its workspace (256-byte aligned). */
struct CholeskyWorkspaceLayout {
  size_t perm, panels, below_rows, runs, relmap, tasks, entry_map, diagonal_slot, factor, diagonal,
      original, work, solution, accumulator, counter, failure;
  bool wide;     ///< 64-bit entry map (factor of more than 2^31 entries).
  size_t total;  ///< Bytes in all.
};

/** @brief The workspace layout of @p plan for a pattern of @p nnz entries. */
inline CholeskyWorkspaceLayout CholeskyLayout(const CholeskyPlan &plan, int64_t nnz) {
  CholeskyWorkspaceLayout l{};
  size_t at = 0;
  auto take = [&at](size_t bytes) {
    const size_t offset = at;
    at += (bytes + 255) / 256 * 256;
    return offset;
  };
  const size_t n = static_cast<size_t>(plan.n), un = static_cast<size_t>(nnz);
  l.wide = plan.factor_size > INT32_MAX;
  const bool updated = [&plan] {
    for (const CholeskyPanel &panel : plan.panels) {
      if (!panel.leaf) {
        return true;
      }
    }
    return false;
  }();
  l.perm = take(n * sizeof(int));
  l.panels = take(plan.panels.size() * sizeof(CholeskyPanel));
  l.below_rows = take(plan.below_rows.size() * sizeof(int));
  l.runs = take(plan.runs.size() * sizeof(CholeskyRun));
  l.relmap = take(static_cast<size_t>(plan.relmap_size) * sizeof(int));
  l.tasks = take(plan.tasks.size() * sizeof(CholeskyTask));
  l.entry_map = take(un * (l.wide ? sizeof(int64_t) : sizeof(int)));
  l.diagonal_slot = take(updated ? n * sizeof(int64_t) : 0);
  l.factor = take(static_cast<size_t>(plan.factor_size) * sizeof(float));
  l.diagonal = take(static_cast<size_t>(plan.diagonal_size) * sizeof(float));
  l.original = take(n * sizeof(float));
  l.work = take(n * sizeof(float));
  l.solution = take(n * sizeof(float));
  l.accumulator = take(n * sizeof(float));
  l.counter = take(plan.panels.size() * sizeof(int));
  l.failure = take(sizeof(int));
  l.total = at;
  return l;
}

}  // namespace detail

inline size_t SparseCholeskyPlan::WorkspaceBytes(int64_t nnz) const {
  return detail::CholeskyLayout(plan_, nnz).total;
}

}  // namespace kernels
}  // namespace cunls
