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

#include <memory>
#include <vector>

#include "cunls/common/types.h"
#include "cunls/linear_solver/block_tridiagonal_solver.h"
#include "cunls/linear_solver/stage_layout.h"
#include "cunls/minimizer/linear_system.h"

namespace cunls {

/**
 * @brief The normal equations of a problem that is block tridiagonal in time
 * (trajectories, MPC), held in the stage blocks of BlockTridiagonalSolver.
 *
 * The minimizer uses it when MinimizerOptions::sparse_linear_solver_type is
 * BlockTridiagonal (with LinearSystemType::Assembled). Compared with
 * NormalEquations, H never exists as a sparse matrix:
 *
 * - Assemble() contracts every factor's Jacobian (a warp per factor) and adds
 *   H_f = J_fᵀ J_f straight into the D (stage k) and C (stages k, k + 1)
 *   blocks, located by StageLayout: no CSR pattern, no maps per entry.
 * - Solve() hands H and the modifications (column scale, damping, mask, in
 *   slot order) to BlockTridiagonalSolver::SolveBlocks, which applies them as
 *   it loads each stage: no working copy of the matrix.
 * - The diagonal and the curvature δᵀHδ are read from the blocks.
 *
 * Requires Problem::SetStateStages; Initialize throws if factors couple
 * stages that are not adjacent or two subproblems.
 */
class StageBlockSystem : public LinearSystem {
 public:
  /** @param check_failures See BlockTridiagonalSolver (safety checks read the pivot count back). */
  explicit StageBlockSystem(bool check_failures);

  void Initialize(cudaStream_t stream, const Problem &problem, int num_cols,
                  const std::vector<bool> &reorderable) override;
  size_t JacobianValuesSize() const override { return jacobian_values_size_; }
  void Assemble(cudaStream_t stream, const Problem &problem, const float *jacobians,
                const float *residuals, dvector<float> &rhs) override;
  void ExtractHessianDiagonal(cudaStream_t stream, dvector<float> &diagonal) const override;
  bool PrepareSolver(cudaStream_t stream, const Problem &problem, const dvector<float> &rhs,
                     dvector<float> &step) override;
  bool Solve(cudaStream_t stream, const dvector<float> &rhs, dvector<float> &step) override;
  void StepCurvature(cudaStream_t stream, const dvector<float> &step, ProblemPartition &partition,
                     float *out) const override;

 private:
  /** @brief One residual batch: its factors' columns, located once. */
  struct Batch {
    int num_factors = 0;
    int num_rows = 0;           ///< Residual rows per factor.
    int num_columns = 0;        ///< Jacobian columns per factor.
    dvector<int> column_slot;   ///< [num_factors x num_columns]: slot of each column, -1 constant.
    dvector<int> column_index;  ///< [num_factors x num_columns]: reduced column, -1 constant.
  };

  StageLayout layout_;
  BlockTridiagonalSolver solver_;
  std::vector<Batch> batches_;
  size_t jacobian_values_size_ = 0;
  dvector<int> slot_column_;             ///< Per slot: its reduced column, -1 for padding.
  dvector<int> column_slot_;             ///< Per reduced column: its slot.
  dvector<float> hessian_;               ///< H in the solver's block layout (D, then C).
  mutable dvector<float> hessian_step_;  ///< H δ (StepCurvature).
  dvector<float> slot_scale_;            ///< Column scale in slot order (Solve).
  dvector<float> slot_damping_;          ///< Damping in slot order (Solve).
  dvector<float> slot_mask_;             ///< Mask in slot order (Solve).
};

}  // namespace cunls
