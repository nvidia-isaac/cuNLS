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

#include "cunls/common/types.h"
#include "cunls/linear_solver/sparse_linear_solver_base.h"
#include "cunls/linear_solver/stage_layout.h"

namespace cunls {

/**
 * @brief Direct solver for normal equations that are block tridiagonal in
 * time: trajectory optimization and MPC (one subproblem per trajectory).
 *
 * The ordering comes from the problem: Problem::SetStateStages gives every
 * state a stage (time index), Problem::SetProblemPartition the subproblem.
 * Within a subproblem, the unknowns of stage k form one block; factors may
 * only couple the same or adjacent stages, so the matrix of each subproblem
 * is block tridiagonal with blocks D_k (stage k) and C_k (stages k, k+1).
 * Initialize checks this and fails (false, with a logged error) otherwise.
 *
 * Solve: block Cholesky (the Riccati recursion of LQR) per subproblem,
 * S_0 = D_0, W_k = L_{k-1}^{-1} C_{k-1}, S_k = D_k - W_kᵀ W_k = L_k L_kᵀ,
 * then forward and back substitution. One warp per subproblem, blocks in
 * shared memory, O(K m³) work for K stages of at most m unknowns (m <= 32).
 * Stages smaller than m are padded with identity rows. No host
 * synchronization: the solve can be captured in a CUDA graph. A non-positive
 * pivot (a singular system) is counted on the device and replaced by a tiny
 * positive one. With safety checks enabled (MinimizerOptions::
 * disable_safety_checks = false) Solve reads the count back and fails, so the
 * minimizer throws; with them disabled (the default; required for CUDA-graph
 * capture) the solve stays free of host synchronization.
 *
 * Known gaps (measured on an RTX PRO 5000 Blackwell):
 *
 * - The minimizer drives it through its stage-block system (StageBlockSystem),
 *   which assembles H in the stage-block layout and calls SolveBlocks(): no
 *   CSR Hessian, no scatter, no working copy. The CSR entry points serve
 *   standalone use.
 * - A single long horizon is latency bound: the recursion is serial in the
 *   stages, ~1.4 µs (M = 5) to ~5 µs (M = 16) per stage, i.e. 72 µs for
 *   K = 51, M = 5 and 205 µs for K = 41, M = 16. Fix: parallel (cyclic)
 *   reduction across stages for long horizons with few subproblems.
 * - Stage blocks are limited to M <= 32 unknowns (one warp, one row per
 *   lane); larger stages would need a multi-warp variant.
 */
/**
 * @brief Modifications of the matrix that BlockTridiagonalSolver::SolveBlocks
 * applies as it loads each stage, per stage slot (StageLayout's slot order;
 * padding slots are ignored): the factored matrix is S H S + diag(damping),
 * with the unknowns of zero mask held (zero row and column, positive
 * diagonal). nullptr: no scale (1), no damping (0), no mask (1).
 */
struct StageModifications {
  const float *scale = nullptr;
  const float *damping = nullptr;
  const float *mask = nullptr;
};

class BlockTridiagonalSolver : public SparseLinearSolver {
 public:
  using SparseLinearSolver::Initialize;  // the BSR overloads: block storage is not supported

  bool Initialize(cudaStream_t stream, const Problem &problem, const CSRSparseMatrix &spd_matrix,
                  const dvector<float> &rhs, dvector<float> &result) override;

  /**
   * @brief Sets the solver up for `layout` without a CSR pattern, for
   * SolveBlocks() (the minimizer's stage-block system). Allocates; does not
   * synchronize.
   */
  void Initialize(cudaStream_t stream, const StageLayout &layout);
  /**
   * @brief Factors the matrix `hessian` (2 P K m² floats in the stage-block
   * layout: the D blocks, stage k with itself, full; then the C blocks, stage
   * k with k + 1; each m x m row-major) modified by `mods`, and solves for
   * `rhs`. `hessian` is read only: the factors go to the solver's own storage,
   * so the same H can be solved again with other modifications (a new
   * Levenberg-Marquardt damping). Same checks and synchronization as
   * SolveStoredMatrix().
   */
  bool SolveBlocks(cudaStream_t stream, const float *hessian, const StageModifications &mods,
                   const dvector<float> &rhs, dvector<float> &result);
  void DisableSafetyChecks() override { safety_checks_enabled_ = false; }

  /** @brief Largest stage block size supported (one warp per subproblem). */
  static constexpr int kMaxStageSize = 32;

  /**
   * @brief The stage blocks: P*K*m*m D blocks, then as many C blocks; the
   * entry map sends each CSR entry of the pattern to its block slot, or -1
   * for an entry not stored (the lower block C_{k-1}ᵀ of a row).
   */
  SolverMatrixStorage MatrixStorage() override { return {blocks_.data(), entry_slot_.data()}; }

  /** @brief Zeroes the blocks the solve reads (the D blocks only for K = 1). */
  void ClearMatrixStorage(cudaStream_t stream) override;

  /** @brief Factors the blocks in MatrixStorage() and solves (see the class comment). */
  bool SolveStoredMatrix(cudaStream_t stream, const dvector<float> &rhs,
                         dvector<float> &result) override;

 private:
  /** @brief The forward and backward passes: `source` modified by `mods` into blocks_. */
  bool Run(cudaStream_t stream, const float *source, const StageModifications &mods,
           const dvector<float> &rhs, dvector<float> &result);

  int num_problems_ = 0;  ///< P
  int num_sms_ = 1;       ///< SMs of the device (Initialize); P > 16 SMs packs warps per block
  int num_stages_ = 0;    ///< K (the largest stage index + 1)
  int stage_size_ = 0;    ///< m (the largest stage block)
  size_t num_rows_ = 0;
  /// Per CSR entry: index into blocks_ (D blocks, then C blocks), or -1 (lower half).
  dvector<int> entry_slot_;
  /// Per row of the system: index into the stage vectors (p, k, offset).
  dvector<int> row_slot_;
  /// Per (p, k): number of unknowns of the stage (rows past it are padding).
  dvector<int> stage_sizes_;
  dvector<float> blocks_;      ///< P*K*m*m D blocks (then L), P*K*m*m C blocks (then W).
  dvector<float> vectors_;     ///< P*K*m right-hand side, then solution.
  dvector<int> num_singular_;  ///< Non-positive pivots of the last Solve.
  bool safety_checks_enabled_ = true;
};

}  // namespace cunls
