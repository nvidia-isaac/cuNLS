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

#include <string>

#include "cunls/common/cudss_helper.h"
#include "cunls/linear_solver/sparse_linear_solver_base.h"

namespace cunls {

/**
 * @brief Configuration options for the cuDSS-based sparse linear solver: the
 * threading of its host-side operations.
 */
struct cuDSSLinearSolverOptions {
  int nthreads = 1;  ///< Number of threads for host-side operations.
  std::string threading_lib_path =
      "";  ///< Path to the threading library (empty disables multi-threading).
};

/**
 * @brief Sparse linear solver using NVIDIA's cuDSS library.
 *
 * This class provides a high-performance solver for sparse linear systems
 * Ax = b where A is symmetric positive definite. It uses NVIDIA's cuDSS
 * library for GPU-accelerated direct factorization.
 */
class cuDSSLinearSolver : public SparseLinearSolver {
 public:
  /**
   * @brief Constructs a cuDSS linear solver.
   *
   * @param options Threading settings of the cuDSS host-side operations.
   */
  cuDSSLinearSolver(cuDSSLinearSolverOptions options = cuDSSLinearSolverOptions());

  /**
   * @brief cuDSS's symbolic analysis (reordering) of the CSR pattern (a BSR
   * pattern is rejected). The cuDSS handle is bound to `stream` on first use.
   */
  bool Analyze(cudaStream_t stream, const Problem &problem, const SparsityPattern &pattern) final;

  /** @brief The values of the pattern, in its layout (the identity map; nothing to zero). */
  SolverMatrixStorage MatrixStorage(cudaStream_t stream) final;

  /** @brief cuDSS's factorization phase on the stored values. `row_active` is not used. */
  bool Factorize(cudaStream_t stream, const int *row_active) final;

  /** @brief cuDSS's solve phase with the factors of the last Factorize(). */
  bool Solve(cudaStream_t stream, const dvector<float> &rhs, dvector<float> &x) final;

 private:
  /** @brief Runs cuDSS phase `phase` on the stored values with `rhs` and `x` as the vectors. */
  void Execute(cudaStream_t stream, int phase, const dvector<float> &rhs, dvector<float> &x);

  /**
   * @brief The cuDSS handle, bound to @p stream; the first call also attaches
   * device_mem_pool_ to it (the handle is kept for the solver's lifetime).
   */
  void *Handle(cudaStream_t stream);

  const CSRSparseMatrix *pattern_ = nullptr;  ///< The pattern of Analyze() (not owned).
  dvector<float> values_;                     ///< MatrixStorage(): its values.
  dvector<float>
      scratch_;  ///< A vector of the system's size: the analysis and factorization's b, x.

  cuDSSLinearSolverOptions options_;  ///< Solver configuration.

  // Declaration order is destruction order reversed: the pool outlives the handle,
  // the handle outlives the data made with it.
  cuDSSDeviceMemPool device_mem_pool_;  ///< Reusable pool for cuDSS allocations.
  cuDSSHandle cudss_handle_;            ///< Owns the cuDSS handle used for all solver phases.
  bool pool_attached_ = false;          ///< device_mem_pool_ is attached to cudss_handle_.
  cuDSSData cudss_data_;                ///< cuDSS data object storing internal solver state.

  cuDSSConfig cudss_config_;  ///< cuDSS configuration for solver parameters.
};
}  // namespace cunls
