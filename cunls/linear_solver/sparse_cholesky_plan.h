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
 * @file sparse_cholesky_plan.h
 * @brief The result of the sparse Cholesky analysis (host): ordering, panels, update runs and
 * the program of the numeric phase.
 */

#pragma once

#include <cstdint>
#include <vector>

#include "cunls/linear_solver/sparse_cholesky_types.h"

namespace cunls {
namespace kernels {
namespace detail {

/**
 * @brief The symbolic analysis of a sparse SPD matrix: the fill-reducing ordering, the
 * supernodal structure of the factor L, and the program of the numeric phase with its index
 * maps.
 *
 * L is stored as panels (CholeskyPanel). A panel's level is one more than the highest level
 * among the panels that update it, so the panels of a level are independent.
 *
 * The numeric phase runs `program`, a list of kernel launches: per level the factor launches,
 * then the update launches; then the backward launches, levels in reverse. Every policy of the
 * numeric phase is decided here, once: which panels take a warp instead of CTAs
 * (kCholeskySmallPanelRows, kCholeskyMinSmallPanelsPerLevel), the warp width of a launch, and
 * that a root panel (no rows below) is solved backward by its factor task (it has no backward
 * task).
 */
struct CholeskyPlan {
  using Panel = CholeskyPanel;
  using Run = CholeskyRun;
  using Phase = CholeskyPhase;
  using Task = CholeskyTask;
  using Launch = CholeskyLaunch;

  int n = 0;                    ///< Matrix size.
  std::vector<int> perm;        ///< Permuted column -> original column.
  std::vector<Panel> panels;    ///< Panels in column order.
  std::vector<int> below_rows;  ///< Below rows (permuted indices, ascending) of all panels.
  int64_t factor_size = 0;      ///< Floats of the factor storage.
  int64_t diagonal_size = 0;    ///< Floats of the factored diagonal blocks.
  std::vector<Run> runs;        ///< Update runs of all panels.
  int64_t relmap_size = 0;      ///< Entries of the relative map (see Run).

  int num_levels = 0;           ///< Levels of the schedule.
  std::vector<Task> tasks;      ///< The tasks of all launches, launch by launch.
  std::vector<Launch> program;  ///< The numeric phase, in order (see the struct comment).

  // Statistics of the analysis (for logs and tests).
  int num_supervariables = 0;  ///< Groups of consecutive columns with identical structure.
  int num_supernodes = 0;      ///< Supernodes before splitting into panels.
  int num_small_panels = 0;    ///< Panels that take a warp.
  double flops = 0.0;          ///< Factorization flops (multiply-add counted as 2).
  const char *ordering = "";   ///< Name of the chosen ordering.
};

/**
 * @brief Analyzes the pattern of a symmetric matrix, given as its supervariables (groups of
 * consecutive columns with identical patterns: a state's tangent block, or several states) and
 * their graph.
 *
 * Two fill-reducing orderings of the supervariable graph are built and the one with the lower
 * estimated factorization time kept (a fixed latency per sequential panel step plus the flops):
 *   - approximate minimum degree on the quotient graph (least fill on irregular graphs:
 *     covisibility, bundle adjustment, random loop closures);
 *   - nested dissection with balanced breadth-first level-set separators and minimum-degree
 *     leaves (short level schedules and less fill on chains and grids: trajectories,
 *     visual-inertial windows, pose graphs with local loop closures).
 * Fundamental supernodes are amalgamated with their parents where that saves a panel step at no
 * more than 50% explicit zeros, then cut into panels.
 *
 * @param n Matrix size.
 * @param supervariable_start First column of every supervariable, then n.
 * @param adjacency_offsets Per supervariable: offsets into @p adjacency (CSR).
 * @param adjacency Neighbor supervariables (without the supervariable itself).
 *
 * Defined in sparse_cholesky_analysis.h (header-only).
 */
inline CholeskyPlan AnalyzeCholesky(int n, const std::vector<int> &supervariable_start,
                                    const std::vector<int> &adjacency_offsets,
                                    const std::vector<int> &adjacency);

}  // namespace detail
}  // namespace kernels
}  // namespace cunls
