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

#include "cunls/linear_solver/block_sparse_cholesky_solver.h"
#include "cunls/linear_solver/block_sparse_pcg_solver.h"
#include "cunls/linear_solver/block_tridiagonal_solver.h"
#include "cunls/linear_solver/cudss_sparse_linear_solver.h"
#include "cunls/linear_solver/dense_cholesky_solver.h"
#include "cunls/linear_solver/dense_linear_solver.h"
#include "cunls/linear_solver/dense_qr_solver.h"
#include "cunls/linear_solver/sparse_linear_solver_base.h"

namespace cunls {

/**
 * @brief Selects the linear solver backend for the Gauss-Newton system.
 */
enum class SparseLinearSolverType {
  cuDSS,             ///< Sparse direct solver using NVIDIA's cuDSS library
                     ///< (optional dependency, loaded at run time).
  DenseLDLT,         ///< Densifies the coefficient matrix and solves with a custom
                     ///< CUDA pivoted LDLT kernel.
  DenseCholesky,     ///< Densifies the coefficient matrix and solves with cuSOLVER
                     ///< Cholesky factorization (cusolverDnSpotrf /
                     ///< cusolverDnSpotrs).  Requires SPD matrix.
  DenseQR,           ///< Densifies the coefficient matrix and solves with cuSOLVER
                     ///< QR factorization (cusolverDnSgeqrf / cusolverDnSormqr /
                     ///< cublasStrsm). Works for any non-singular square matrix.
  BlockSparsePCG,    ///< Block-Jacobi preconditioned CG.  Iterative solver for
                     ///< SPD normal equations; the diagonal tiles follow the
                     ///< state batches (e.g. 6x6 for SE3, mixed sizes allowed).
                     ///< Skips the sparse direct factorization cost; the
                     ///< preconditioner is refactored on every Solve.
  BlockTridiagonal,  ///< Block Cholesky of systems that are block tridiagonal
                     ///< in time (trajectories, MPC): needs the states'
                     ///< stages (Problem::SetStateStages). One warp per
                     ///< subproblem, no host synchronization.
  /**
   * Supernodal sparse Cholesky on the GPU without external dependencies
   * (BlockSparseCholeskySolver): fill-reducing ordering, dense panels of at
   * most 64 columns, level-scheduled kernels. Requires an SPD matrix. The
   * default backend, and the default solver of the reduced system of
   * LinearSystemType::SchurComplement.
   */
  BlockSparseCholesky,
};

/**
 * @brief Configuration struct for sparse linear solvers.
 *
 * Contains solver-specific configuration options. Only the member
 * corresponding to the chosen SparseLinearSolverType is used:
 *  - cuDSS: uses @c cudss_solver_options.
 *  - BlockSparsePCG: uses @c block_sparse_pcg_options.
 *  - BlockSparseCholesky, BlockTridiagonal, DenseLDLT, DenseCholesky,
 *    DenseQR: no additional configuration.
 */
struct SparseLinearSolverConfig {
  /**
   * @brief Detect a failed factorization (a non-positive or non-finite pivot)
   * by reading a status back after Factorize() (dense backends,
   * BlockSparseCholesky, BlockTridiagonal): one stream synchronization per
   * factorization (DenseLDLT: also one per solve). Off: no read-back; a failure
   * shows as non-finite results.
   * cuDSS and PCG have no such check. The minimizers set it from
   * MinimizerOptions::disable_safety_checks (the value in
   * MinimizerOptions::sparse_linear_solver_config is not read). Default: true
   */
  bool safety_checks = true;
  /** @brief Options of the cuDSS backend (mode, threading). */
  cuDSSLinearSolverOptions cudss_solver_options;
  /** @brief Options of the BlockSparsePCG backend (tolerances, layout, H p mode). */
  BlockSparsePCGOptions block_sparse_pcg_options;
};

/**
 * @brief Smart pointer type for sparse linear solvers.
 */
using SparseLinearSolverPtr = std::unique_ptr<SparseLinearSolver>;

/**
 * @brief Factory function to create a sparse linear solver.
 *
 * Creates and returns a solver instance based on the specified type and
 * configuration.
 *
 * @param type The type of solver to create.
 * @param config Solver-specific configuration options.
 * @return A unique pointer to the created solver instance.
 */
SparseLinearSolverPtr CreateSparseLinearSolver(SparseLinearSolverType type,
                                               const SparseLinearSolverConfig &config);

}  // namespace cunls
