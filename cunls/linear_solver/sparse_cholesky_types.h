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
 * @file sparse_cholesky_types.h
 * @brief The plain data types shared by the host analysis and the device code of the sparse
 * Cholesky factorization: tuning constants, panels, update runs and the launch program.
 * No standard library beyond fixed-width integers, so device code compiled at run time
 * (NVRTC) can include it.
 */

#pragma once

#if defined(__CUDACC_RTC__)
#include <cuda/std/cstdint>
#else
#include <cstdint>
#endif

#if defined(__CUDACC__)
#define CUNLS_KERNELS_HD __host__ __device__
#else
#define CUNLS_KERNELS_HD
#endif

namespace cunls {
namespace kernels {
namespace detail {

#if defined(__CUDACC_RTC__)
using int64_t = cuda::std::int64_t;
#else
using std::int64_t;
#endif

/** @brief Widest panel (columns) of the supernodal factor; one CTA factors a panel's diagonal. */
constexpr int kCholeskyPanelWidth = 64;

/** @brief Rows of a panel processed by one CTA (factor-solve and update tiles). */
constexpr int kCholeskyTileRows = 64;

/**
 * @brief Most rows (its diagonal block plus the rows below it) of a small panel: one warp,
 * a lane per row, factors it, applies its updates and solves it backward (many small
 * independent subproblems, e.g. batched inverse kinematics, and the small supernodes of
 * chains and graphs). Taller panels take the CTA kernels.
 */
constexpr int kCholeskySmallPanelRows = 32;

/**
 * @brief Small panels a level needs before they take the warp kernels: a warp works through
 * its panel serially, so it wins on throughput (many panels per SM), while with fewer panels
 * the CTA kernels finish them in about one wave with less latency each (e.g. the levels of a
 * single chain).
 */
constexpr int kCholeskyMinSmallPanelsPerLevel = 256;

/**
 * @brief The warp width of a small panel of `width` columns: the warp kernels are compiled for at
 * most 8, 16 or 32 columns, so a launch of narrow panels needs fewer registers (more resident
 * warps). A launch is compiled for the widest panel of its level.
 */
CUNLS_KERNELS_HD constexpr int CholeskyWarpWidth(int width) {
  return width <= 8 ? 8 : width <= 16 ? 16 : 32;
}

/**
 * @brief A panel of L: up to kCholeskyPanelWidth consecutive columns (permuted order) with
 * identical structure below their diagonal block, stored dense and column-major: the first
 * `width` rows are its own columns (the diagonal block, lower triangle used), the remaining
 * rows its below rows.
 */
struct CholeskyPanel {
  int col;          ///< First column (permuted order).
  int width;        ///< Columns, at most kCholeskyPanelWidth.
  int height;       ///< Rows: width plus the rows below the diagonal block.
  int rows_offset;  ///< Offset of its below rows in the plan's below_rows.
  /// No panel updates it (level 0): its diagonal block is still A's when it is factored, so
  /// the zero-pivot test reads A's diagonal there (no copy of it is needed).
  bool leaf;
  int64_t offset;  ///< Offset of its column-major values in the factor storage.
  /// Offset of its factored diagonal block L_D (width x width, column-major, the reciprocals
  /// of its diagonal on the diagonal), for the backward substitution; -1 for a root (no rows
  /// below), which its factor task solves backward.
  int64_t diagonal_offset;
};

/**
 * @brief A run of a panel's below rows that are the columns of one target panel: the update
 * L_b L_bᵀ of the source panel restricted to those columns and to the rows from the run on
 * goes to the target.
 */
struct CholeskyRun {
  int source;             ///< Source panel.
  int target;             ///< Target panel.
  int begin;              ///< First below-row position (of the source) in the run.
  int end;                ///< One past the last.
  int64_t relmap_offset;  ///< Offset in the relative map of the target positions of below
                          ///< rows begin... of the source (the map is built on the device).
};

/** @brief What a launch does with each of its tasks. */
enum class CholeskyPhase : char {
  kFactor,    ///< Factor a panel and take its step of the forward substitution (a root: also
              ///< its backward solve).
  kUpdate,    ///< Apply a run's update to its target panel.
  kBackward,  ///< Take a panel's step of the backward substitution.
};

/** @brief One task of a launch: for a CTA, a tile of at most kCholeskyTileRows below rows. */
struct CholeskyTask {
  int index;      ///< The panel (factor, backward) or the run (update).
  int row_begin;  ///< First below row (position) of the CTA's tile, at or after an update's
                  ///< run; 0 for a warp, which handles the whole panel or run.
};

/** @brief One kernel launch of the numeric phase: tasks [first_task, first_task + num_tasks). */
struct CholeskyLaunch {
  CholeskyPhase phase;  ///< What each task does.
  int warp_width;  ///< 0: a CTA per task; 8, 16 or 32: a warp per task, the kernel compiled for
                   ///< panels of at most that many columns (CholeskyWarpWidth of the widest).
  int first_task;  ///< Offset of its tasks in the plan's tasks.
  int num_tasks;   ///< Tasks (CTAs or warps).
};

}  // namespace detail
}  // namespace kernels
}  // namespace cunls
