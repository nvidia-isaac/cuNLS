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

#include "cunls/linear_solver/sparse_linear_solver.h"

#include <stdexcept>
#include <string>

#include "cunls/common/cudss_helper.h"

namespace cunls {

/** @copydoc CreateSparseLinearSolver
 * @throws std::invalid_argument If an unsupported solver type is specified.
 * @throws std::runtime_error If @p type is cuDSS and cunls was built with
 *         CUNLS_ENABLE_CUDSS=OFF.
 */
SparseLinearSolverPtr CreateSparseLinearSolver(SparseLinearSolverType type,
                                               const SparseLinearSolverConfig &config) {
  switch (type) {
    case SparseLinearSolverType::cuDSS:
#ifdef CUNLS_ENABLE_CUDSS
      return std::make_unique<cuDSSLinearSolver>(config.cudss_solver_options);
#else
      throw std::runtime_error(
          "SparseLinearSolverType::cuDSS is unavailable: cunls was built with "
          "CUNLS_ENABLE_CUDSS=OFF. Rebuild with -DCUNLS_ENABLE_CUDSS=ON or choose "
          "another solver type.");
#endif
    case SparseLinearSolverType::DenseLDLT:
      return std::make_unique<DenseLDLTSolver>(config.safety_checks);
    case SparseLinearSolverType::DenseCholesky:
      return std::make_unique<DenseCholeskySolver>(config.safety_checks);
    case SparseLinearSolverType::DenseQR:
      return std::make_unique<DenseQRSolver>(config.safety_checks);
    case SparseLinearSolverType::BlockSparsePCG:
      return std::make_unique<BlockSparsePCGSolver>(config.block_sparse_pcg_options);
    case SparseLinearSolverType::BlockTridiagonal:
      return std::make_unique<BlockTridiagonalSolver>(config.safety_checks);
    case SparseLinearSolverType::BlockSparseCholesky:
      return std::make_unique<BlockSparseCholeskySolver>(config.safety_checks);
    default:
      throw std::invalid_argument("Invalid sparse linear solver type " +
                                  std::to_string(static_cast<int>(type)));
  }
}

}  // namespace cunls
