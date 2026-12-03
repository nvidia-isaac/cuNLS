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
#include <string>
#include <vector>

namespace cunls {

class Problem;

/**
 * @brief The stage ordering of a problem's free unknowns, for systems that are
 * block tridiagonal in time (Problem::SetStateStages, Problem::SetProblemPartition).
 *
 * Every reduced column (free tangent component, in the order of the normal
 * equations) belongs to subproblem p, stage k, at an offset within the stage.
 * Its slot `(p K + k) m + offset` indexes the stage vectors; the stage blocks
 * are P K blocks D (stage k with itself) and as many C (stage k with k + 1),
 * each m x m, row-major, D blocks first. Stages smaller than m are padded.
 * Shared by BlockTridiagonalSolver and the minimizer's stage-block system.
 */
struct StageLayout {
  int num_problems = 0;  ///< P.
  int num_stages = 0;    ///< K, the largest stage index + 1.
  int stage_size = 0;    ///< m, the largest stage.
  /// Per reduced column: its slot (p K + k) m + offset.
  std::vector<int> column_slot;
  /// Per (p, k): unknowns of the stage (rows past it are padding).
  std::vector<int> stage_sizes;

  /** @brief Floats of the D blocks (and of the C blocks): P K m². */
  size_t BlockFloats() const {
    return static_cast<size_t>(num_problems) * num_stages * stage_size * stage_size;
  }

  /** @brief Floats of the stage vectors: P K m. */
  size_t VectorFloats() const {
    return static_cast<size_t>(num_problems) * num_stages * stage_size;
  }

  /**
   * @brief The layout of `problem`'s free unknowns (reads its stages,
   * partition and constant ids back: synchronizes `stream`).
   *
   * @param num_columns The reduced columns the layout must cover.
   * @param max_stage_size Largest stage block supported.
   * @param[out] layout The layout, valid when the result is empty.
   * @return Empty on success, else why the problem has no such layout.
   */
  static std::string Build(cudaStream_t stream, const Problem &problem, size_t num_columns,
                           int max_stage_size, StageLayout *layout);
};

}  // namespace cunls
