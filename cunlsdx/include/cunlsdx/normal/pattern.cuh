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
 * @file pattern.cuh
 * @brief Write offsets of the sparse storages (normal/assembly.cuh) from the caller's sorted
 * CSR / BSR pattern: binary search once per pattern, not per iteration. Device code only:
 * compiles with NVRTC.
 */

#pragma once

namespace cunlsdx {
namespace normal {

/**
 * @brief Where tile column `col` sits in tile row `row` of a sorted CSR / BSR pattern, counted
 * from the row's start, or -1 if the row does not hold it. Binary search over the row: one call
 * per (item, state pair) per pattern, not per iteration.
 */
template <typename Offset>
__device__ inline int FindInRow(const Offset *row_offsets, const int *col_indices, int row,
                                int col) {
  Offset lo = row_offsets[row], hi = row_offsets[row + 1];
  const Offset begin = lo;
  while (lo < hi) {
    const Offset mid = lo + (hi - lo) / 2;
    if (col_indices[mid] < col) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo < row_offsets[row + 1] && col_indices[lo] == col ? static_cast<int>(lo - begin) : -1;
}

/**
 * @brief Fills an item's B x B write_offsets table (BsrStorage, CsrStorage) from a sorted
 * pattern of tile size block_size (1 for CSR): entry a * B + b is where state b's first tile
 * sits in state a's first tile row, -1 for a fixed state or a block the pattern does not hold
 * (the triangle a view leaves out). For kUpper the diagonal block is found from its first tile.
 *
 * Requires a pattern at state granularity: every tile row of a state holds the same tile columns
 * (as a pattern built from the factors' state blocks does). The offset found in a state's first
 * row then holds in all its rows; a pattern sparser inside a state block would make the storages
 * write to the wrong column.
 */
template <typename Offset>
__device__ inline void FindWriteOffsets(int num_states, const int *columns, int block_size,
                                        const Offset *row_offsets, const int *col_indices,
                                        int *write_offsets) {
  for (int a = 0; a < num_states; ++a) {
    for (int b = 0; b < num_states; ++b) {
      write_offsets[a * num_states + b] =
          columns[a] < 0 || columns[b] < 0
              ? -1
              : FindInRow(row_offsets, col_indices, columns[a] / block_size,
                          columns[b] / block_size);
    }
  }
}

}  // namespace normal
}  // namespace cunlsdx
