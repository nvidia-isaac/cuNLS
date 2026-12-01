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
 * @file assembly.cuh
 * @brief The Gauss-Newton normal equations H δ = -g, H = Σ JᵀJ, g = Σ Jᵀr, from linearized
 * factor items, into the storages NVIDIA's solvers take. Device code only: compiles with NVRTC.
 *
 * This is where cuNLSDx stops and the caller's linear solver starts. The items are in the
 * FactorItems layout (cunlsdx/core/items.h), already robust-weighted if a loss applies
 * (cunlsdx/loss/robust_loss.cuh). Two choices:
 *
 *   storage (where entries go)                    solvers
 *   DenseStorage   row-major n x n                cuSolverDx potrf / potrs, Warp tile_cholesky
 *   BsrStorage     square s x s tiles, row-major  Warp BsrMatrix, cuSPARSE BSR, AmgX
 *   CsrStorage     BSR with s = 1                 cuDSS (any view), cuSOLVER, AmgX
 *   (any struct with Hessian(a, i, b, j) and Gradient(a, i) returning float * or nullptr)
 *
 *   mapping (who computes an item)
 *   ScatterItemWarp   the 32 lanes of a warp share an item: coalesced loads, the J (J + 1) / 2
 *                     entries split among lanes. The default: 4x to 28x faster than one thread
 *                     per item for J = 12 (cunlsdx/benchmarks/normal_bench.cu).
 *   ScatterItem       one thread per item, O(m J²) work on that thread; for very small J or
 *                     when the caller already runs one item per thread.
 *
 * The sparse storages take a per-item table of write offsets, which FindWriteOffsets
 * (normal/pattern.cuh) fills from the caller's sorted pattern once per pattern. Building the
 * pattern is the caller's (host) work. Damping and the step's accept / reject are in
 * cunlsdx/step/lm_gn.cuh.
 */

#pragma once

#include "cunlsdx/core/items.h"

namespace cunlsdx {
namespace normal {

/**
 * @brief Which part of the symmetric H a storage keeps (the matrix views of cuDSS). kLower keeps
 * entries with row >= column, kUpper those with row <= column. In block storage (BSR) the view
 * selects whole tiles (tile row >= tile column for kLower) and keeps diagonal tiles entire.
 */
enum class View : int { kFull = 0, kLower = 1, kUpper = 2 };

/**
 * @brief Dense storage: H row-major n x n (leading dimension ld) and g (n). The tangent of item
 * state b starts at row and column columns[b] (< 0: a fixed state, skipped). A column-major H
 * is the same matrix: H is symmetric, so use kUpper for a column-major lower triangle.
 */
struct DenseStorage {
  const int *columns;  ///< B entries: first row / column of each state of the item.
  float *H;            ///< n x n, row-major.
  int ld;              ///< Leading dimension of H.
  float *g;            ///< n.
  View view = View::kFull;

  /** @brief Address of entry (i, j) of block (a, b), or nullptr if not stored. */
  __device__ float *Hessian(int a, int i, int b, int j) const {
    if (columns[a] < 0 || columns[b] < 0) return nullptr;
    const int row = columns[a] + i, col = columns[b] + j;
    if ((view == View::kLower && row < col) || (view == View::kUpper && row > col)) return nullptr;
    return H + static_cast<long long>(row) * ld + col;
  }
  /** @brief Address of entry i of state a's gradient, or nullptr. */
  __device__ float *Gradient(int a, int i) const {
    return columns[a] < 0 ? nullptr : g + columns[a] + i;
  }
};

/**
 * @brief Block sparse row storage with square s x s tiles (s = block_size), row-major within a
 * tile: Warp's BsrMatrix, cuSPARSE's BSR (row-major blocks), AmgX's block CSR.
 *
 * The tangent of item state b starts at row and column columns[b] (< 0: fixed), and s divides
 * every free state's tangent size and start, so a state covers whole tiles. The pattern keeps
 * each state's tiles contiguous and in order within a tile row, as any sorted pattern does.
 * write_offsets[a * B + b] (B = num_states) is where the first tile of state b sits in the
 * first tile row of state a, counted from that row's start, or -1 when the view leaves block
 * (a, b) out; FindWriteOffsets fills it. Tile (I, J) of block (a, b) is then tile
 * row_offsets[a's first tile row + I] + write_offsets[a * B + b] + J (minus I for kUpper, whose
 * rows start at the diagonal), so every tile row of a state must hold the same tile columns
 * (a pattern at state granularity; see FindWriteOffsets). Offset is the type of row_offsets
 * (int, or long long for cuDSS's 64-bit offsets).
 */
template <typename Offset>
struct BsrStorage {
  const int *columns;         ///< B entries: first row / column of each state of the item.
  int num_states;             ///< B.
  int block_size;             ///< s (1: scalar CSR).
  const Offset *row_offsets;  ///< Tile rows + 1 offsets of the pattern.
  const int *write_offsets;   ///< B x B table of the item (FindWriteOffsets).
  float *values;              ///< Tiles of s x s floats, in pattern order.
  float *g;                   ///< Gradient, one entry per scalar row.
  View view = View::kFull;

  /** @brief Address of entry (i, j) of block (a, b), or nullptr if not stored. */
  __device__ float *Hessian(int a, int i, int b, int j) const {
    const int offset = write_offsets[a * num_states + b];
    if (columns[a] < 0 || columns[b] < 0 || offset < 0) return nullptr;
    const int s = block_size;
    const int tile_row = (columns[a] + i) / s, tile_col = (columns[b] + j) / s;
    if ((view == View::kLower && tile_row < tile_col) ||
        (view == View::kUpper && tile_row > tile_col)) {
      return nullptr;
    }
    long long tile = static_cast<long long>(row_offsets[tile_row]) + offset + j / s;
    if (view == View::kUpper) tile -= i / s;
    return values + tile * s * s + ((columns[a] + i) % s) * s + (columns[b] + j) % s;
  }
  /** @brief Address of entry i of state a's gradient, or nullptr. */
  __device__ float *Gradient(int a, int i) const {
    return columns[a] < 0 ? nullptr : g + columns[a] + i;
  }
};

/**
 * @brief Scalar CSR storage, as cuDSS takes it (cudssMatrixCreateCsr, any view, base zero): BSR
 * with 1 x 1 tiles. Entry (i, j) of block (a, b) is values[row_offsets[columns[a] + i] +
 * write_offsets[a * B + b] + j] (minus i for kUpper).
 */
template <typename Offset>
__device__ inline BsrStorage<Offset> CsrStorage(const int *columns, int num_states,
                                                const Offset *row_offsets, const int *write_offsets,
                                                float *values, float *g, View view = View::kFull) {
  return {columns, num_states, 1, row_offsets, write_offsets, values, g, view};
}

namespace detail {

/** Local column c of an item -> (state slot, offset in the state's tangent). */
__device__ inline int Slot(const int *dims, int c, int *offset) {
  int b = 0;
  while (c >= dims[b]) c -= dims[b++];
  *offset = c;
  return b;
}

template <bool kAtomic>
__device__ inline void Add(float *p, float v) {
  if (p == nullptr) return;
  if constexpr (kAtomic) {
    atomicAdd(p, v);
  } else {
    *p += v;
  }
}

/** Packed index p of the lower triangle (row-wise, j <= i) -> (i, j). */
__device__ inline void TriangleEntry(int p, int *i, int *j) {
  int r = static_cast<int>((sqrtf(8.f * p + 1.f) - 1.f) * 0.5f);
  while (r * (r + 1) / 2 > p) --r;  // guard the float rounding of the root
  while ((r + 1) * (r + 2) / 2 <= p) ++r;
  *i = r;
  *j = p - r * (r + 1) / 2;
}

/** Adds H_item(i, j) = v (i >= j, local columns) to both triangles of `storage`. */
template <bool kAtomic, typename Storage>
__device__ inline void AddHessianEntry(const Storage &storage, const int *dims, int i, int j,
                                       float v) {
  int oi, oj;
  const int a = Slot(dims, i, &oi), b = Slot(dims, j, &oj);
  Add<kAtomic>(storage.Hessian(a, oi, b, oj), v);
  // Off-diagonal local entries go to both triangles (also when one state fills both slots of
  // the item, so the two land in the same block).
  if (i != j) Add<kAtomic>(storage.Hessian(b, oj, a, oi), v);
}

template <bool kAtomic, typename Storage>
__device__ inline void AddGradientEntry(const Storage &storage, const int *dims, int i, float v) {
  int oi;
  const int a = Slot(dims, i, &oi);
  Add<kAtomic>(storage.Gradient(a, oi), v);
}

}  // namespace detail

/**
 * @brief Adds one item to `storage`, on the calling thread: its m x J Jacobian `jacobian`
 * (row-major, J = sum of dims[0..num_states)) and m residuals `residual` give H_item = JᵀJ and
 * g_item = Jᵀr, O(m J²) work. kAtomic: add with atomicAdd, for several threads adding to one
 * system at once; otherwise plain adds. The storage must be zeroed first. Prefer ScatterItemWarp
 * unless J is very small.
 */
template <bool kAtomic, typename Storage>
__device__ inline void ScatterItem(const float *jacobian, const float *residual, int m,
                                   int num_states, const int *dims, const Storage &storage) {
  int J = 0;
  for (int b = 0; b < num_states; ++b) J += dims[b];
  for (int i = 0; i < J; ++i) {
    float gi = 0.f;
    for (int k = 0; k < m; ++k) gi += jacobian[k * J + i] * residual[k];
    detail::AddGradientEntry<kAtomic>(storage, dims, i, gi);
    for (int j = 0; j <= i; ++j) {
      float hij = 0.f;
      for (int k = 0; k < m; ++k) hij += jacobian[k * J + i] * jacobian[k * J + j];
      detail::AddHessianEntry<kAtomic>(storage, dims, i, j, hij);
    }
  }
}

/** @brief ScatterItem of item t of `items` (FactorItems layout). */
template <bool kAtomic, typename Storage>
__device__ inline void ScatterItem(const FactorItems &items, int t, int m, int num_states,
                                   const int *dims, const Storage &storage) {
  int J = 0;
  for (int b = 0; b < num_states; ++b) J += dims[b];
  ScatterItem<kAtomic>(items.jacobians + static_cast<long long>(t) * m * J,
                       items.residuals + static_cast<long long>(t) * m, m, num_states, dims,
                       storage);
}

/** @brief Floats of `stage` ScatterItemWarp needs per warp: m J + m. */
__host__ __device__ constexpr int WarpStageFloats(int m, int num_cols) { return m * num_cols + m; }

/**
 * @brief The largest WarpStageFloats of cuNLSDx's built-in factors: the SL(4) between factor,
 * m = 15, J = 30 (465 floats). A stage of this size per warp fits every built-in factor.
 */
constexpr int kMaxWarpStageFloats = WarpStageFloats(15, 30);

/**
 * @brief Adds one item to `storage` with the 32 lanes of a warp (all lanes call it with the same
 * item; `lane` = lane index). The lanes load its m x J Jacobian `jacobian` (row-major) and m
 * residuals `residual` into `stage` (WarpStageFloats(m, J) floats of the warp's own shared
 * memory; kMaxWarpStageFloats fits every built-in factor) with coalesced loads, then split the
 * J (J + 1) / 2 Hessian and J gradient entries among them, each an atomicAdd (lanes of one item,
 * and other warps, may hit the same entry). The storage must be zeroed first.
 */
template <typename Storage>
__device__ inline void ScatterItemWarp(const float *jacobian, const float *residual, int m,
                                       int num_states, const int *dims, float *stage, int lane,
                                       const Storage &storage) {
  int J = 0;
  for (int b = 0; b < num_states; ++b) J += dims[b];
  for (int k = lane; k < m * J; k += 32) stage[k] = jacobian[k];
  for (int k = lane; k < m; k += 32) stage[m * J + k] = residual[k];
  __syncwarp();
  const float *r = stage + m * J;
  const int pairs = J * (J + 1) / 2;
  for (int p = lane; p < pairs + J; p += 32) {
    if (p < pairs) {
      int i, j;
      detail::TriangleEntry(p, &i, &j);
      float v = 0.f;
      for (int k = 0; k < m; ++k) v += stage[k * J + i] * stage[k * J + j];
      detail::AddHessianEntry<true>(storage, dims, i, j, v);
    } else {
      const int i = p - pairs;
      float v = 0.f;
      for (int k = 0; k < m; ++k) v += stage[k * J + i] * r[k];
      detail::AddGradientEntry<true>(storage, dims, i, v);
    }
  }
  __syncwarp();  // `stage` may be reused for the warp's next item
}

/** @brief ScatterItemWarp of item t of `items` (FactorItems layout). */
template <typename Storage>
__device__ inline void ScatterItemWarp(const FactorItems &items, int t, int m, int num_states,
                                       const int *dims, float *stage, int lane,
                                       const Storage &storage) {
  int J = 0;
  for (int b = 0; b < num_states; ++b) J += dims[b];
  ScatterItemWarp(items.jacobians + static_cast<long long>(t) * m * J,
                  items.residuals + static_cast<long long>(t) * m, m, num_states, dims, stage, lane,
                  storage);
}

}  // namespace normal
}  // namespace cunlsdx
