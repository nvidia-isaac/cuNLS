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
 * @file sparse_cholesky_kernels.cuh
 * @brief The kernels of the sparse Cholesky factorization: setup (supervariables, assembly map,
 * relative map) and the numeric phase (one kernel per task kind, wrapping the device part's task
 * routines). Internal to cunls/linear_solver/sparse_cholesky.cuh.
 *
 * Every kernel is a template, so the header can be included in several translation units.
 */

#pragma once

#include "cunls/linear_solver/sparse_cholesky_tasks.cuh"

namespace cunls {
namespace kernels {
namespace detail {
namespace kernels {

using cholesky::Args;
using cholesky::kThreads;
using cholesky::kWarpsPerBlock;
using cholesky::PanelRowPosition;
using Panel = CholeskyPanel;
using Run = CholeskyRun;
using Task = CholeskyTask;

/** One warp per row: flag[i] = 1 if row i starts a supervariable (its pattern differs from row i -
 * 1). */
template <int kBlock = kThreads>
__global__ void SupervariableKernel(int n, const int *row_offsets, const int *col_ids, int *flag) {
  const int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
  if (i >= n) {
    return;
  }
  bool differs = i == 0;
  if (i > 0) {
    const int a = row_offsets[i - 1], b = row_offsets[i], c = row_offsets[i + 1];
    if (c - b != b - a) {
      differs = true;
    } else {
      bool d = false;
      for (int k = lane; k < b - a; k += 32) {
        d = d || col_ids[a + k] != col_ids[b + k];
      }
      differs = __any_sync(0xffffffffu, d);
    }
  }
  if (lane == 0) {
    flag[i] = differs;
  }
}

/**
 * One warp per supervariable v: its neighbors, from the pattern of its first
 * row (column indices ascending, so a neighbor's columns are consecutive).
 * Counts them when `adjacency` is null, else writes them at offsets[v].
 */
template <int kBlock = kThreads>
__global__ void AdjacencyKernel(int nb, const int *first_row, const int *row_offsets,
                                const int *col_ids, const int *supervariable, const int *offsets,
                                int *count, int *adjacency) {
  const int v = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
  if (v >= nb) {
    return;
  }
  const int r = first_row[v], begin = row_offsets[r], end = row_offsets[r + 1];
  int written = 0;
  for (int base = begin; base < end; base += 32) {
    const int e = base + lane;
    bool keep = false;
    int u = -1;
    if (e < end) {
      u = supervariable[col_ids[e]];
      keep = u != v && (e == begin || u != supervariable[col_ids[e - 1]]);
    }
    const unsigned mask = __ballot_sync(0xffffffffu, keep);
    if (adjacency != nullptr && keep) {
      adjacency[offsets[v] + written + __popc(mask & ((1u << lane) - 1))] = u;
    }
    written += __popc(mask);
  }
  if (adjacency == nullptr && lane == 0) {
    count[v] = written;
  }
}

/**
 * One warp per row i of A: the factor offset of every nonzero (i, j) whose
 * permuted position (i', j') is in the lower triangle, else -1. The row i'
 * is found in the panel of column j' (PanelRowPosition). diagonal_index[i'] =
 * the nonzero (i, i).
 */
template <typename Index>
__global__ void AssemblyMapKernel(int n, const int *row_offsets, const int *col_ids,
                                  const int *iperm, const int *col_panel, const Panel *panels,
                                  const int *below_rows, Index *dst, int *diagonal_index) {
  const int i = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
  if (i >= n) {
    return;
  }
  const int ip = iperm[i];
  for (int e = row_offsets[i] + lane; e < row_offsets[i + 1]; e += 32) {
    const int jp = iperm[col_ids[e]];
    Index d = -1;
    if (ip >= jp) {
      const int p = col_panel[jp];
      const Panel panel = panels[p];
      const int pos = PanelRowPosition(panel, below_rows, ip);
      d = static_cast<Index>(panel.offset + static_cast<int64_t>(jp - panel.col) * panel.height +
                             pos);
      if (ip == jp) {
        diagonal_index[ip] = e;
      }
    }
    dst[e] = d;
  }
}

/**
 * The relative map: for run r (one warp), the positions in its target panel
 * of the source's below rows from the run on (PanelRowPosition).
 */
template <int kBlock = kThreads>
__global__ void RelmapKernel(int num_runs, const Run *runs, const Panel *panels,
                             const int *below_rows, int *relmap) {
  const int r = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
  if (r >= num_runs) {
    return;
  }
  const Run run = runs[r];
  const Panel source = panels[run.source], target = panels[run.target];
  const int *rows = below_rows + source.rows_offset;
  const int count = source.height - source.width;
  for (int i = run.begin + lane; i < count; i += 32) {
    relmap[run.relmap_offset + i - run.begin] = PanelRowPosition(target, below_rows, rows[i]);
  }
}

/**
 * out[i] = in[perm[i]]; with `diagonal_slot`, also original[i] = the diagonal entry of A at
 * permuted column i, read from the assembled factor (factor[diagonal_slot[i]], 0 without one)
 * before the factorization updates it.
 */
template <int kBlock = kThreads>
__global__ void PermuteKernel(int n, const int *perm, const float *in, float *out,
                              const int64_t *diagonal_slot, const float *factor, float *original) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    out[i] = in[perm[i]];
    if (diagonal_slot != nullptr) {
      const int64_t d = diagonal_slot[i];
      original[i] = d >= 0 ? factor[d] : 0.f;
    }
  }
}

/**
 * diagonal_slot[i] = the factor offset of A's diagonal entry at permuted column i, or -1 for
 * none and for the columns of leaf panels (which read it from their own storage).
 */
template <typename Index>
__global__ void DiagonalSlotKernel(int n, const int *diagonal_index, const Index *dst,
                                   const int *col_panel, const Panel *panels,
                                   int64_t *diagonal_slot) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    const int e = diagonal_index[i];
    diagonal_slot[i] = e >= 0 && !panels[col_panel[i]].leaf ? static_cast<int64_t>(dst[e]) : -1;
  }
}

/** out[perm[i]] = in[i]. */
template <int kBlock = kThreads>
__global__ void UnpermuteKernel(int n, const int *perm, const float *in, float *out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    out[perm[i]] = in[i];
  }
}

/** One CTA per task: FactorTaskByBlock. */
template <int kBlock = kThreads>
__global__ void __launch_bounds__(kThreads) FactorKernel(Args args, const Task *tasks, int) {
  cholesky::FactorTaskByBlock(args, tasks[blockIdx.x]);
}

/** One CTA per task: UpdateTaskByBlock. */
template <int kBlock = kThreads>
__global__ void __launch_bounds__(kThreads) UpdateKernel(Args args, const Task *tasks, int) {
  cholesky::UpdateTaskByBlock(args, tasks[blockIdx.x]);
}

/** One CTA per task: BackwardTaskByBlock. */
template <int kBlock = kThreads>
__global__ void __launch_bounds__(kThreads) BackwardKernel(Args args, const Task *tasks, int) {
  cholesky::BackwardTaskByBlock(args, tasks[blockIdx.x]);
}

/** One warp per task: FactorTaskByWarp<W>, with W (W + 1) floats of shared memory per warp. */
template <int W>
__global__ void __launch_bounds__(32 * kWarpsPerBlock)
    FactorKernelByWarp(Args args, const Task *tasks, int count) {
  __shared__ float l_root[kWarpsPerBlock][W * (W + 1)];  // a root's columns of L, per warp
  const int item = blockIdx.x * kWarpsPerBlock + threadIdx.x / 32;
  if (item >= count) {
    return;  // the whole warp
  }
  cholesky::FactorTaskByWarp<W>(args, tasks[item], l_root[threadIdx.x / 32]);
}

/** One warp per task: UpdateTaskByWarp<W>. */
template <int W>
__global__ void __launch_bounds__(32 * kWarpsPerBlock)
    UpdateKernelByWarp(Args args, const Task *tasks, int count) {
  const int item = blockIdx.x * kWarpsPerBlock + threadIdx.x / 32;
  if (item >= count) {
    return;  // the whole warp
  }
  cholesky::UpdateTaskByWarp<W>(args, tasks[item]);
}

/** One warp per task: BackwardTaskByWarp<W>. */
template <int W>
__global__ void __launch_bounds__(32 * kWarpsPerBlock)
    BackwardKernelByWarp(Args args, const Task *tasks, int count) {
  const int item = blockIdx.x * kWarpsPerBlock + threadIdx.x / 32;
  if (item >= count) {
    return;  // the whole warp
  }
  cholesky::BackwardTaskByWarp<W>(args, tasks[item]);
}

/** values[dst[e]] = csr_values[e] for every entry of A's lower triangle (dst[e] >= 0). */
template <typename Index>
__global__ void ScatterKernel(int64_t nnz, const Index *dst, const float *csr_values,
                              float *factor) {
  const int64_t e = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (e < nnz) {
    const Index d = dst[e];
    if (d >= 0) {
      factor[d] = csr_values[e];
    }
  }
}

}  // namespace kernels
}  // namespace detail
}  // namespace kernels
}  // namespace cunls
